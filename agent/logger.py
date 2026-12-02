"""Member 6: per-iteration logging to tests/test_logs/."""

from datetime import datetime
import json
import os

ALLOWED_ACTIONS = {
    "predict_credit_risk",
    "search_lending_policies",
    "query_loan_graph",
    "ask_user",
    "final_answer",
}

LOG_DIR = os.path.join("tests", "test_logs")


def create_log_entry(
    iteration: int,
    action: str,
    reasoning: str | None = None,
    tool_input: dict | None = None,
    tool_output: dict | str | None = None,
) -> dict:
    """Create one Log Entry dict matching CONTRACTS.md Section 4."""
    if action not in ALLOWED_ACTIONS:
        raise ValueError(f"Invalid action '{action}'. Allowed: {sorted(ALLOWED_ACTIONS)}")

    if action in {"ask_user", "final_answer"}:
        tool_input = None
        tool_output = None
    elif isinstance(tool_output, str):
        try:
            tool_output = json.loads(tool_output)
        except json.JSONDecodeError:
            tool_output = {"raw": tool_output}

    return {
        "iteration": iteration,
        "reasoning": reasoning,
        "action": action,
        "tool_input": tool_input,
        "tool_output": tool_output,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def save_run_log(
    logs: list[dict],
    user_input: str,
    final_answer: str | None = None,
    scenario: str | None = None,
    filename: str | None = None,
    mode: str = "live",
    log_dir: str = LOG_DIR,
) -> str:
    """Save a run's log entries as a JSON file in tests/test_logs/."""
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    if not filename:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{scenario or f'run_{stamp}'}.json"
    if not filename.endswith(".json"):
        filename += ".json"

    data = {
        "scenario": scenario,
        "mode": mode,
        "timestamp": timestamp,
        "user_input": user_input,
        "final_answer": final_answer,
        "iterations_used": max((entry.get("iteration", 0) for entry in logs), default=0),
        "logs": logs,
    }

    path = os.path.join(log_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return path
