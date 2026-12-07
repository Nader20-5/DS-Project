"""Members 4+5: LLM node, tool node, conditional edges, iteration limit (max 5)"""
import json
import os
from datetime import datetime

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

from agent.logger import create_log_entry
from agent.prompts import SYSTEM_PROMPT
from agent.state import AgentState

from tools.ml_tool import predict_credit_risk

try:
    from tools.rag_tool import search_lending_policies
except ImportError:
    def search_lending_policies(query: str, k: int = 3) -> dict:
        """Search lending policies and financial concepts like DTI."""
        return {"status": "error", "message": "rag_tool not implemented yet."}

try:
    from tools.graph_tool import query_loan_graph
except ImportError:
    def query_loan_graph(loan_product: str, question_type: str) -> dict:
        """Query loan products, required documents, policies, and alternatives."""
        return {"status": "error", "message": "graph_tool not implemented yet."}

# Members 4: Configuration
load_dotenv()
MAX_ITERATIONS = 5
OLLAMA_MODEL = os.getenv("LLM_MODEL", "llama3.1")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_NUM_GPU = int(os.getenv("OLLAMA_NUM_GPU", "0"))

# Members 5: Tool function mapping
TOOL_FUNCTIONS = {
    "predict_credit_risk": predict_credit_risk,
    "search_lending_policies": search_lending_policies,
    "query_loan_graph": query_loan_graph,
}

# Members 4: Initialize LLM & bind tools
llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
    num_gpu=OLLAMA_NUM_GPU,
)
llm_with_tools = llm.bind_tools(list(TOOL_FUNCTIONS.values()))


# Members 4: LLM node
def llm_node(state: AgentState):
    iteration = state.get("iteration", 0)
    next_iteration = iteration + 1
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(state["messages"])
    tool_logs = list(state.get("tool_logs", []))

    if next_iteration >= MAX_ITERATIONS:
        # Force a final answer on the 5th iteration without calling more tools
        limit_msg = SystemMessage(
            content="Maximum iteration limit (5) reached. Do not call any more tools. "
                    "Provide your final answer now clearly stating what you found so far "
                    "and what remains unresolved."
        )
        response = llm.invoke(messages + [limit_msg])
    else:
        response = llm_with_tools.invoke(messages)

    if not getattr(response, "tool_calls", None):
        content_text = str(getattr(response, "content", ""))
        if next_iteration >= MAX_ITERATIONS:
            action = "final_answer"
        elif "?" in content_text or "؟" in content_text:
            action = "ask_user"
        else:
            action = "final_answer"
        tool_logs.append(
            create_log_entry(
                iteration=next_iteration,
                action=action,
                reasoning=None,
            )
        )

    return {
        "messages": [response],
        "iteration": next_iteration,
        "tool_logs": tool_logs,
    }


# Members 5: Run tool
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

def _normalize_llm_args(tool_name: str, tool_args: dict) -> dict:
    """Convert numeric/boolean strings emitted by small local LLMs into proper Python types."""
    if not isinstance(tool_args, dict):
        return tool_args
    cleaned = dict(tool_args)

    if tool_name == "predict_credit_risk":
        for int_field in ("age", "credit_history_years"):
            val = cleaned.get(int_field)
            if isinstance(val, str) and val.strip().lstrip("-").isdigit():
                cleaned[int_field] = int(val.strip())

        for float_field in ("annual_income", "employment_years", "loan_amount", "interest_rate"):
            val = cleaned.get(float_field)
            if isinstance(val, str):
                try:
                    num = float(val.strip())
                    if num == num and abs(num) != float("inf"):
                        cleaned[float_field] = num
                except ValueError:
                    pass

        val = cleaned.get("previous_default")
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "yes", "y", "1"):
                cleaned["previous_default"] = True
            elif low in ("false", "no", "n", "0"):
                cleaned["previous_default"] = False

    elif tool_name == "search_lending_policies":
        val = cleaned.get("k")
        if isinstance(val, str) and val.strip().lstrip("-").isdigit():
            cleaned["k"] = int(val.strip())

    return cleaned
# Members 5: Tool node
def tool_node(state: AgentState):
    last_message = state["messages"][-1]
    tool_messages = []
    tool_logs = list(state.get("tool_logs", []))

    for tool_call in getattr(last_message, "tool_calls", []) or []:
        tool_name = tool_call["name"]
        tool_args = _normalize_llm_args(tool_name, tool_call.get("args") or {})

        result = _run_tool(tool_name, tool_args)

        tool_messages.append(
            ToolMessage(
                content=json.dumps(result, ensure_ascii=False, default=str),
                tool_call_id=tool_call["id"],
            )
        )

        try:
            log_entry = create_log_entry(
                iteration=state.get("iteration", 0),
                action=tool_name,
                reasoning=None,
                tool_input=tool_args,
                tool_output=result,
            )
        except Exception:
            log_entry = {
                "iteration": state.get("iteration", 0),
                "reasoning": None,
                "action": tool_name,
                "tool_input": tool_args,
                "tool_output": result,
                "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
        tool_logs.append(log_entry)

    return {"messages": tool_messages, "tool_logs": tool_logs}


# Members 4: Conditional Edges
def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    iteration = state.get("iteration", 0)

    if getattr(last_message, "tool_calls", None) and iteration < MAX_ITERATIONS:
        return "tools"
    return END


# Members 4: Build LangGraph
workflow = StateGraph(AgentState)
workflow.add_node("llm", llm_node)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "llm")
workflow.add_conditional_edges(
    "llm",
    should_continue,
    {
        "tools": "tools",
        END: END,
    },
)
workflow.add_edge("tools", "llm")

# Members 4: Compile Graph
graph = workflow.compile()