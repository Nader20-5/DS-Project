"""Member 4: AgentState (messages, iteration, tool_logs)"""
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    iteration: int   # starts at 0, max 5
    tool_logs: list  # list of log entries