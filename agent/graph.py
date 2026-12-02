"""Members 4+5: LLM node, tool node, conditional edges, iteration limit (max 5)"""
import json
from datetime import datetime

from langchain_core.messages import ToolMessage
from agent.logger import log_iteration

from tools.ml_tool import predict_credit_risk
from tools.rag_tool import search_lending_policies
from tools.graph_tool import query_loan_graph

#Members 5: Tool function mapping
TOOL_FUNCTIONS = {
    "predict_credit_risk": predict_credit_risk,
    "search_lending_policies": search_lending_policies,
    "query_loan_graph": query_loan_graph
}

#Members 5: Run tool 
def _run_tool(tool_name: str, tool_args: dict) -> dict:
    """Run one tool and ALWAYS return a Contract-shaped dict."""
    try:
        if tool_name not in TOOL_FUNCTIONS:
            raise ValueError(
                f"Unknown tool: {tool_name}. "
                f"Available tools: {', '.join(TOOL_FUNCTIONS)}"
            )

        result = TOOL_FUNCTIONS[tool_name](**tool_args)

        if not isinstance(result, dict):
            raise TypeError("Tool must return a dictionary")
        if result.get("status") not in ("ok", "error"):
            raise ValueError("Invalid tool response: missing or bad 'status'")
        return result

    except TypeError as e:
        return {
            "status": "error",
            "message": f"Invalid arguments for {tool_name}: {e}. "
                       f"Check the tool's required fields.",
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

#Members 5: Tool node
def tool_node(state):
    last_message = state["messages"][-1]
    tool_messages = []
    tool_logs = list(state.get("tool_logs", []))

    for tool_call in getattr(last_message, "tool_calls", []) or []:
        tool_name = tool_call["name"]
        tool_args = tool_call.get("args") or {}

        result = _run_tool(tool_name, tool_args)

        tool_messages.append(
            ToolMessage(
                content=json.dumps(result, ensure_ascii=False, default=str),
                tool_call_id=tool_call["id"],
            )
        )

        log_entry = {
            "iteration": state.get("iteration", 0),
            "reasoning": None,
            "action": tool_name,
            "tool_input": tool_args,
            "tool_output": result,
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        tool_logs.append(log_entry)

        try:
            log_iteration(log_entry)
        except Exception as e:
            print(f"Logging error: {e}")

    return {"messages": tool_messages, "tool_logs": tool_logs}

"""Members 4: Conditional Edges"""

"""Members 4: Build LangGraph"""

"""Members 4: Compile Graph"""

