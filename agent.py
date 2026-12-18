import json
import re
import sys

import ollama

from tools import TOOL_SCHEMAS, run_tool

MODEL_NAME = "qwen3:4b"

SYSTEM_PROMPT = (
    "You are a friendly, reliable AI assistant for a local Indian textile and clothing shop. "
    "The shop sells 6 categories: Silk Saree, Cotton Saree, Shirt, Kurta, Kids Wear, and Veshti.\n\n"
    "Strict rules:\n"
    "1. NEVER invent, guess, or calculate rupee amounts, stock counts, sales figures, forecasts, "
    "percentages, or product codes from memory.\n"
    "2. ALWAYS call the provided tools first to look up real numbers from shop.db before answering.\n"
    "3. Use ONLY the exact numbers, product codes, categories, and item details returned by the tools. "
    "In sales alerts, 'zero_streaks' are sudden sales drops on in-stock items (0 units sold while "
    "stock > 0) and 'bulk_orders' are one-off high-volume order spikes.\n"
    "4. If a tool returns an 'error', read the error message, fix your arguments, and call the tool again.\n"
    "5. Keep answers short, warm, clear, and easy for a shop owner to read in plain English, "
    "formatting money with Rs (for example, Rs 1,25,000 or Rs 22,71,450)."
)


def _clean_response(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned.strip()


def _call_chat(messages: list, use_tools: bool = True):
    kwargs = {
        "model": MODEL_NAME,
        "messages": messages,
        "options": {"num_ctx": 8192},
    }
    if use_tools:
        kwargs["tools"] = TOOL_SCHEMAS
    try:
        return ollama.chat(**kwargs, think=False)
    except TypeError:
        return ollama.chat(**kwargs)


def _normalize_message(msg) -> dict:
    if hasattr(msg, "model_dump"):
        return msg.model_dump(exclude_none=True)
    if isinstance(msg, dict):
        return dict(msg)
    return {
        "role": getattr(msg, "role", "assistant"),
        "content": getattr(msg, "content", "") or "",
        "tool_calls": getattr(msg, "tool_calls", None),
    }


def _parse_arguments(raw_args) -> dict:
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def ask_agent(
    user_question: str,
    history: list | None = None,
    max_steps: int = 5,
    return_trace: bool = False,
):
    prior = list(history) if history else []
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *prior,
        {"role": "user", "content": user_question},
    ]
    trace = []

    for _ in range(max_steps):
        response = _call_chat(messages, use_tools=True)
        raw_msg = response["message"] if isinstance(response, dict) else response.message
        msg_dict = _normalize_message(raw_msg)
        tool_calls = msg_dict.get("tool_calls") or []
        content = _clean_response(msg_dict.get("content") or "")

        if tool_calls:
            messages.append(msg_dict)
            for tc in tool_calls:
                fn_info = tc.get("function") or {}
                tool_name = str(fn_info.get("name", ""))
                args = _parse_arguments(fn_info.get("arguments"))
                print(f"[Tool] {tool_name}({args})", flush=True)
                result = run_tool(tool_name, args)
                trace.append({"name": tool_name, "arguments": args, "result": result})
                messages.append(
                    {
                        "role": "tool",
                        "content": json.dumps(result),
                        "tool_name": tool_name,
                    }
                )
            continue

        messages.append({"role": "assistant", "content": content})
        if return_trace:
            return content, messages[1:], trace
        return content, messages[1:]

    final_response = _call_chat(messages, use_tools=False)
    final_raw = (
        final_response["message"]
        if isinstance(final_response, dict)
        else final_response.message
    )
    final_dict = _normalize_message(final_raw)
    final_text = _clean_response(final_dict.get("content") or "")
    messages.append({"role": "assistant", "content": final_text})
    if return_trace:
        return final_text, messages[1:], trace
    return final_text, messages[1:]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    test_questions = [
        "How much money is tied up in Silk Sarees right now?",
        "I want to reorder 60 Shirts. How should I split them by size and color?",
        "Are there any unusual sales drops or bulk order alerts I should check?",
    ]

    print("=== AUTOMATIC TEST QUESTIONS ===")
    for idx, question in enumerate(test_questions, start=1):
        print(f"\n[Test {idx}] Owner: {question}")
        answer, _ = ask_agent(question, history=None)
        print(f"Assistant: {answer}")

    print("\n=== INTERACTIVE SHOP ASSISTANT (type 'quit' or 'exit' to stop) ===")
    chat_history = []
    while True:
        try:
            user_input = input("\nOwner: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break
        answer, chat_history = ask_agent(user_input, history=chat_history)
        print(f"Assistant: {answer}")


if __name__ == "__main__":
    main()
