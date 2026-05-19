"""
AI MCP Agent

Core responsibilities:

1. Understand user queries
2. Route simple queries directly to tools
3. Use Ollama for reasoning when needed
4. Maintain short-term conversational memory
5. Execute external tools through a tool server
"""

import json
import requests
import ollama

from tools.nlp_parser import parse_query
from router import route_tool
from tools.knowledge_search import search_knowledge
from tools.memory import save_memory, search_memory

# ---------------------------------------------------------
# GLOBAL CONFIGURATION
# ---------------------------------------------------------

CONVERSATION = []

AGENT_MEMORY = {
    "last_city": None
}

MAX_HISTORY = 12
MAX_TOOL_STEPS = 5


# ---------------------------------------------------------
# LOAD TOOL DEFINITIONS
# ---------------------------------------------------------

with open("config/tools.json") as f:
    tools = json.load(f)


# ---------------------------------------------------------
# TOOL EXECUTION
# ---------------------------------------------------------

def call_tool(tool_name, arguments):

    try:
        result = requests.post(
            "http://127.0.0.1:8000/tool",
            json={
                "tool_name": tool_name,
                "parameters": arguments
            },
            timeout=10
        )
        result.raise_for_status()
    except requests.exceptions.RequestException as exc:
        print(f"Tool server unavailable: {exc}")
        return {"error": "Tool server unavailable. Please try again later."}

    try:
        data = result.json()
    except ValueError:
        print("Invalid JSON response from tool server:", result.text)
        return {"error": "Invalid response from tool server."}

    if isinstance(data, dict) and data.get("error"):
        return {"error": data["error"]}

    return data.get("result")


def tool_error(result):
    if isinstance(result, dict) and result.get("error"):
        return result["error"]
    return None


def answer_with_ollama(question, reason=None):
    prompt = "You are a helpful AI assistant. Answer the user's question as clearly as possible."
    if reason:
        prompt += f" {reason}"

    response = ollama.chat(
        model="llama3.2",
        messages=[
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": question
            }
        ]
    )

    message = response.get("message", {})
    return message.get("content") or "I could not generate an answer right now."


def fallback_to_ollama(question, reason=None):
    print("Fallback to Ollama due to tool failure:", reason)
    answer = answer_with_ollama(question, reason=reason)

    save_memory(f"User: {question}")
    save_memory(f"Assistant: {answer}")

    return answer


# ---------------------------------------------------------
# FAST TOOL ROUTER
# ---------------------------------------------------------

def run_router_tools(intent, parsed, question):

    if intent == "weather":

        location = parsed.get("city") or AGENT_MEMORY["last_city"]

        if not location:
          return "Please specify a city."

        geo = call_tool("geocode_location", {"location": location})

        geo_error = tool_error(geo)
        if geo_error:
            # Try knowledge base first before falling back to Ollama
            knowledge_data = search_knowledge(question)
            if knowledge_data:
                context = "\n\n".join(knowledge_data)
                answer = answer_with_ollama(
                    question,
                    reason=f"The geocode tool failed. Using available knowledge instead. Knowledge: {context}"
                )
                save_memory(f"User: {question}")
                save_memory(f"Assistant: {answer}")
                return answer

            return fallback_to_ollama(
                question,
                reason="The geocode tool failed while resolving the location. Answer from the model instead."
            )

        weather = call_tool(
            "get_weather",
            {
                "latitude": geo["latitude"],
                "longitude": geo["longitude"]
            }
        )

        weather_error = tool_error(weather)
        if weather_error:
            return weather_error

        return weather


    elif intent == "time":

        location = parsed.get("city") or AGENT_MEMORY["last_city"]

        if not location:
          return "I don't know which city you mean. Please specify a location."

        geo = call_tool("geocode_location", {"location": location})

        geo_error = tool_error(geo)
        if geo_error:
            return geo_error

        time_data = call_tool(
            "get_time",
            {
                "timezone": geo["timezone"]
            }
        )

        time_error = tool_error(time_data)
        if time_error:
            # Try knowledge base first before falling back to Ollama
            knowledge_data = search_knowledge(question)
            if knowledge_data:
                context = "\n\n".join(knowledge_data)
                answer = answer_with_ollama(
                    question,
                    reason=f"The time tool failed. Using available knowledge instead. Knowledge: {context}"
                )
                save_memory(f"User: {question}")
                save_memory(f"Assistant: {answer}")
                return answer

            return fallback_to_ollama(
                question,
                reason="The time lookup tool failed while resolving the timezone. Answer from the model instead."
            )

        return time_data


    elif intent == "user":

        name = parsed.get("name")

        user_data = call_tool(
            "get_user",
            {
                "name": name
            }
        )

        user_error = tool_error(user_data)
        if user_error:
            # Try knowledge base first before falling back to Ollama
            knowledge_data = search_knowledge(question)
            if knowledge_data:
                context = "\n\n".join(knowledge_data)
                answer = answer_with_ollama(
                    question,
                    reason=f"The database is unavailable. Using available knowledge instead. Knowledge: {context}"
                )
                save_memory(f"User: {question}")
                save_memory(f"Assistant: {answer}")
                return answer

            return fallback_to_ollama(
                question,
                reason="The user lookup tool failed while searching the database. Answer from the model instead."
            )

        return user_data
  
    elif intent == "knowledge":

        query = parsed.get("query")

        knowledge_data = search_knowledge(query)

        return knowledge_data
    
    elif intent == "unknown":
      return None

    return None


# ---------------------------------------------------------
# MAIN AGENT
# ---------------------------------------------------------

def ask_agent(question):

    global CONVERSATION

    # -----------------------------------------------------
    # STEP 1: PARSE QUERY
    # -----------------------------------------------------

    parsed = parse_query(question)

    print("Parsed query:", parsed)

    context_words = [
      "there",
      "that city",
      "same place",
      "over there",
      "that place",
      "in that city",
      "in the same place"
    ]

    if not parsed.get("city"):
      q_lower = question.lower()

      if any(word in q_lower for word in context_words) and AGENT_MEMORY["last_city"]:
        parsed["city"] = AGENT_MEMORY["last_city"]

    if parsed.get("city"):
        AGENT_MEMORY["last_city"] = parsed["city"]

    intent = parsed.get("intent")


    # -----------------------------------------------------
    # STEP 2: FAST ROUTER
    # -----------------------------------------------------

    router_result = run_router_tools(intent, parsed, question)

    if router_result is not None:
        return router_result


    # -----------------------------------------------------
    # STEP 3: INIT CONVERSATION
    # -----------------------------------------------------

    if not CONVERSATION:
        CONVERSATION.append({
            "role": "system",
            "content": """
              You are an AI assistant that can use tools.

              If tool results are provided, use them to answer the user naturally.
              Do not output raw JSON unless asked.
            """
        })


    CONVERSATION.append({
        "role": "user",
        "content": question
    })


    # -----------------------------------------------------
    # STEP 4: TRIM HISTORY
    # -----------------------------------------------------

    if len(CONVERSATION) > MAX_HISTORY:
        del CONVERSATION[1:-MAX_HISTORY]


    # -----------------------------------------------------
    # STEP 5: MEMORY CONTEXT
    # -----------------------------------------------------

    memory = search_memory(question)

    print("MEMORY RESULT:", memory)

    if memory is None:
        memory_text = "Memory store unavailable."
    else:
        memory_text = "\n".join(memory)

    memory_message = {
        "role": "system",
        "content": f"""
          Agent memory:

          Last known city: {AGENT_MEMORY["last_city"]}

          Relevant past conversation:
          {memory_text}
        """
    }

    # -------------------------------------
    # BUILD MESSAGE CONTEXT
    # -------------------------------------

    messages = [CONVERSATION[0]] + [memory_message] + CONVERSATION[1:]



    # -----------------------------------------------------
    # STEP 5.5: KNOWLEDGE SEARCH (RAG)
    # -----------------------------------------------------

    knowledge = search_knowledge(question)

    print("KNOWLEDGE RESULT:", knowledge)

    if knowledge is None:
        print("Knowledge DB unavailable; falling back to Ollama reasoning.")
        answer = answer_with_ollama(
            question,
            reason="Knowledge database is unavailable, so answer from the model directly."
        )

        CONVERSATION.append({
            "role": "assistant",
            "content": answer
        })

        save_memory(f"User: {question}")
        save_memory(f"Assistant: {answer}")

        return answer

    if knowledge:

        context = "\n\n".join(knowledge)

        response = ollama.chat(
            model="llama3.2",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful AI assistant that answers questions using provided knowledge."
                },
                {
                    "role": "user",
                    "content": f"""
                      Use the knowledge below to answer the question.

                      Knowledge:
                      {context}

                      Question:
                      {question}

                      Answer clearly and concisely.
                    """
                }
            ]
        )

        # SAFELY read response
        message = response.get("message", {})
        answer = message.get("content")

        # fallback protection
        if not answer or answer.strip() == "":
            answer = f"""
              Based on the available knowledge:

              {context}
            """

        # save to conversation memory
        CONVERSATION.append({
            "role": "assistant",
            "content": answer
        })

        save_memory(f"User: {question}")
        save_memory(f"Assistant: {answer}")

        return answer


    # -----------------------------------------------------
    # STEP 6: LLM TOOL LOOP
    # -----------------------------------------------------

    ollama_tools = [
        {
            "type": "function",
            "function": tool
        }
        for tool in tools
    ]


    last_tool_call = None

    for step in range(MAX_TOOL_STEPS):

        response = ollama.chat(
            model="llama3.2",
            messages=messages,
            tools=ollama_tools
        )

        message = response["message"]

        print("AI response:", message)

        # -----------------------------
        # TOOL REQUEST
        # -----------------------------
        if "tool_calls" in message:

            tool_call = message["tool_calls"][0]

            tool_name = tool_call["function"]["name"]
            arguments = tool_call["function"]["arguments"]

            if isinstance(arguments, str):
                arguments = json.loads(arguments)

            tool_signature = f"{tool_name}:{arguments}"

            # STOP if tool repeats
            if tool_signature == last_tool_call:
                print("⚠️ Duplicate tool call detected. Stopping.")
                return "⚠️ Tool loop detected."

            last_tool_call = tool_signature

            print("AI selected tool:", tool_name)

            result = call_tool(tool_name, arguments)

            tool_err = tool_error(result)
            if tool_err:
                print("⚠️ Tool returned an error:", tool_err)
                # Try knowledge base first before falling back to Ollama
                knowledge_data = search_knowledge(question)
                if knowledge_data:
                    context = "\n\n".join(knowledge_data)
                    answer = answer_with_ollama(
                        question,
                        reason=f"A tool failed during execution. Using available knowledge instead. Knowledge: {context}"
                    )
                    save_memory(f"User: {question}")
                    save_memory(f"Assistant: {answer}")
                    return answer

                return fallback_to_ollama(
                    question,
                    reason="A tool failed during execution. Answer from the model instead."
                )

            # Safety check — prevents infinite loops if tool returns empty data
            if not result:
                print("⚠️ Tool returned no data.")
                return "⚠️ Tool returned no data."
            
            # Save city in memory when geocode tool runs
            if tool_name == "geocode_location" and "location" in arguments:
                AGENT_MEMORY["last_city"] = arguments["location"]

            tool_message = {
                "role": "tool",
                "tool_name": tool_name,
                "content": json.dumps(result)
            }

            CONVERSATION.append(message)
            CONVERSATION.append(tool_message)

            # rebuild messages instead of mutating it
            messages = [CONVERSATION[0]] + [memory_message] + CONVERSATION[1:]

            continue

        # -----------------------------
        # FINAL ANSWER
        # -----------------------------
        CONVERSATION.append(message)

        answer = message["content"]

        save_memory(f"User: {question}")
        save_memory(f"Assistant: {answer}")

        return answer

    return "⚠️ Tool loop exceeded."


# ---------------------------------------------------------
# CLI TEST MODE
# ---------------------------------------------------------

if __name__ == "__main__":

    while True:

        question = input("\nAsk something: ")

        result = ask_agent(question)

        print("Result:", result)