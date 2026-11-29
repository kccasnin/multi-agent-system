# agent.py
# Lab 1.1 — Coder Agent with two-tier memory
#
# The main loop is already written.
# TODO: implement the body of the chat() function.

"""
Lab 1.2 — Agent Integration Demo
==================================

Run this AFTER all tests pass:
    pytest tests/ -v
    python agent.py

This script wires your three tool handlers into an LLM function-calling
loop and issues a single coding task. A successful run demonstrates the
Lab 1.2 success criterion:

    The agent writes a Python file, executes it, reads the output,
    and reports the result — all in one agentic loop.

You do not need to modify this file.
All LLM calls are routed through Helicone — no OpenAI key required.
"""
import json
from dotenv import load_dotenv

from llm_client import get_client
from schemas import ALL_TOOL_SCHEMAS
from tools import TOOL_HANDLERS
load_dotenv()
import os
from memory import SlidingWindowBuffer, store_memory, build_context, helicone_client

# Reuse the same Helicone-routed client from memory.py
client = helicone_client
MODEL = "gpt-4.1-mini"


def chat(user_input: str, window: SlidingWindowBuffer) -> str:
    """
    Single agent turn. Steps in order:
      1. Call store_memory() to save the user input to long-term memory.
      2. Call window.add() to add the user turn to the sliding window.
      3. Call build_context() to assemble the full message list.
      4. Call the OpenAI API with the assembled messages.
      5. Call window.add() to add the assistant reply to the sliding window.
      6. Return the reply string.
    """
    # Step 1: Save user input to long term memory
    memory_id = store_memory(user_input)

    # Step 2: Add the user turn to the sliding window
    window.add("user", user_input)

    # Step 3: Assemble the full message list for the OpenAI API call
    messages = build_context(user_input, window)

    # Step 4: Call the OpenAI API with the assembled messages
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages
    )

    # Get the assistant's reply from the API response
    assistant_reply = response['choices'][0]['message']['content']

    # Step 5: Add the assistant reply to the sliding window
    window.add("assistant", assistant_reply)

    # Step 6: Return the reply string
    return assistant_reply


def main():
    from memory import SLIDING_WINDOW_SIZE
    print("=== Coder Agent — Lab 1.1 ===")
    print(f"Short-term window: {SLIDING_WINDOW_SIZE} turns | Long-term: Chroma semantic store")
    print("Type 'quit' to exit.\n")

    window = SlidingWindowBuffer()
    turn = 0

    while True:
        user_input = input(f"[Turn {turn + 1}] You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        if not user_input:
            continue
        reply = chat(user_input, window)
        turn += 1
        print(f"Agent: {reply}\n")


if __name__ == "__main__":
    main()



TASK = (
    "Write a Python script called word_freq.py that reads a hardcoded "
    "sample string (use: 'to be or not to be that is the question'), "
    "counts the frequency of each word, and prints the top 5 most common "
    "words with their counts. Then execute it and report the output."
)

SYSTEM_PROMPT = """You are a Coder Agent. Use the available tools to complete coding tasks.

Available tools: read_file, write_file, exec_python

Rules:
- Always write code to a file before executing it.
- After execution, read back the file or report what you observed in stdout.
- If execution fails, read the error, fix the code, and try again (max 2 retries).
- When the task is complete, output DONE and give a one-paragraph summary
  of what you produced.
"""

MAX_ITERATIONS = 10


def dispatch_tool(name: str, arguments: str) -> str:
    """Parse the LLM's tool call and invoke the matching handler."""
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        return (
            f"Error: unknown tool '{name}'. "
            f"Available tools: {list(TOOL_HANDLERS.keys())}"
        )
    try:
        args = json.loads(arguments)
    except json.JSONDecodeError as e:
        return f"Error: could not parse tool arguments as JSON: {e}"
    return handler(**args)


def run_agent(task: str) -> None:
    client = get_client()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    print(f"\n{'=' * 60}")
    print(f"TASK: {task}")
    print(f"{'=' * 60}\n")

    for iteration in range(MAX_ITERATIONS):
        print(f"--- Iteration {iteration + 1} ---")

        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=messages,
            tools=ALL_TOOL_SCHEMAS,
            tool_choice="auto",
        )

        message = response.choices[0].message

        # No tool call → agent has produced its final answer
        if not message.tool_calls:
            print(f"\nAGENT: {message.content}")
            if message.content and "DONE" in message.content.upper():
                print("\n✓ Task complete.")
            break

        # Append the assistant turn (with its tool calls) to history
        messages.append(message)

        # Dispatch each tool call and collect results
        tool_results = []
        for tool_call in message.tool_calls:
            name = tool_call.function.name
            args_raw = tool_call.function.arguments
            preview = args_raw[:120] + ("..." if len(args_raw) > 120 else "")
            print(f"  → {name}({preview})")

            result = dispatch_tool(name, args_raw)
            result_preview = result[:200] + ("..." if len(result) > 200 else "")
            print(f"  ← {result_preview}")

            tool_results.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

        messages.extend(tool_results)

    else:
        print(f"\n⚠ Reached max iterations ({MAX_ITERATIONS}) without a DONE signal.")


if __name__ == "__main__":
    run_agent(TASK)