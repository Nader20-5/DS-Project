"""Member 6: Simple CLI interface for Credit Risk Assessment Assistant."""

import sys
from dotenv import load_dotenv

from agent.logger import save_run_log


def _get_message_text(msg) -> str:
    if isinstance(msg, str):
        return msg
    if isinstance(msg, dict):
        return str(msg.get("content", ""))
    if isinstance(msg, (tuple, list)) and len(msg) >= 2:
        return str(msg[1])
    return str(getattr(msg, "content", msg))


def run_turn(user_input: str, history: list | None = None) -> tuple[str, list, list]:
    """Send one user message to agent.graph and return (answer, tool_logs, messages)."""
    import agent.graph as graph_mod

    history = list(history or [])

    if callable(getattr(graph_mod, "run_agent", None)):
        res = graph_mod.run_agent(user_input)
        return res.get("answer", ""), res.get("tool_logs", []), history

    compiled = getattr(graph_mod, "graph", None) or getattr(graph_mod, "app", None)
    if compiled is None and callable(getattr(graph_mod, "build_graph", None)):
        compiled = graph_mod.build_graph()

    if compiled is None or not callable(getattr(compiled, "invoke", None)):
        raise RuntimeError(
            "agent/graph.py is not implemented yet (expected 'graph', 'app', 'build_graph()', or 'run_agent()')."
        )

    state = {
        "messages": history + [("user", user_input)],
        "iteration": 0,
        "tool_logs": [],
    }
    result = compiled.invoke(state)
    messages = result.get("messages", [])
    answer = _get_message_text(messages[-1]) if messages else ""
    return answer, result.get("tool_logs", []), messages


def main() -> int:
    load_dotenv()

    # Optional single-query mode: python app.py --query "..."
    if len(sys.argv) >= 3 and sys.argv[1] in {"--query", "-q"}:
        query = " ".join(sys.argv[2:])
        try:
            answer, logs, _ = run_turn(query)
        except Exception as exc:
            print(f"[Agent Unavailable] {exc}")
            return 1
        print(f"\nAssistant:\n{answer}\n")
        if logs:
            path = save_run_log(logs=logs, user_input=query, final_answer=answer)
            print(f"[Saved log -> {path}]")
        return 0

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

        try:
            answer, logs, history = run_turn(user_input, history)
        except Exception as exc:
            print(f"\n[Agent Unavailable] {exc}\n")
            continue

        print(f"\nAssistant:\n{answer}\n")
        for entry in logs:
            print(f"  [iter {entry['iteration']}] {entry['action']}")
        if logs:
            path = save_run_log(logs=logs, user_input=user_input, final_answer=answer)
            print(f"[Saved log -> {path}]\n")


if __name__ == "__main__":
    raise SystemExit(main())
