"""Member 6: Simple CLI interface for Credit Risk Assessment Assistant."""

import sys
from dotenv import load_dotenv

from agent.logger import save_run_log


def _text(msg) -> str:
    if isinstance(msg, tuple) and len(msg) >= 2:
        return str(msg[1])
    if isinstance(msg, dict):
        return str(msg.get("content", ""))
    return str(getattr(msg, "content", msg))


def run_turn(user_input: str, history: list | None = None) -> tuple[str, list, list]:
    """Run one user turn through agent.graph.graph and return (answer, tool_logs, messages)."""
    from agent.graph import graph

    result = graph.invoke({
        "messages": list(history or []) + [("user", user_input)],
        "iteration": 0,
        "tool_logs": [],
    })
    messages = result.get("messages", [])
    answer = _text(messages[-1]) if messages else ""
    return answer, result.get("tool_logs", []), messages


def _handle_query(user_input: str, history: list | None = None) -> tuple[list, int]:
    try:
        answer, logs, new_history = run_turn(user_input, history)
    except Exception as exc:
        print(f"\n[Agent Unavailable] {exc}\n")
        return list(history or []), 1

    print(f"\nAssistant:\n{answer}\n")
    for entry in logs:
        print(f"  [iter {entry['iteration']}] {entry['action']}")
    if logs:
        path = save_run_log(logs=logs, user_input=user_input, final_answer=answer)
        print(f"[Saved log -> {path}]\n")
    return new_history, 0


def main() -> int:
    load_dotenv()

    if len(sys.argv) >= 3 and sys.argv[1] in {"--query", "-q"}:
        _, code = _handle_query(" ".join(sys.argv[2:]))
        return code

    print("=== Credit Risk Assessment Assistant (CLI) ===")
    print("Type 'exit' to quit or 'reset' to clear chat.\n")

    history = []
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            return 0
        if user_input.lower() in {"reset", "clear"}:
            history = []
            print("Chat cleared.\n")
            continue

        history, _ = _handle_query(user_input, history)


if __name__ == "__main__":
    raise SystemExit(main())
