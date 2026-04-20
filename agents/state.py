from typing import Annotated, List
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class ReviewIQState(TypedDict):
    # Full message history across all nodes
    messages: Annotated[list, add_messages]

    # Original user query — set at entry, never modified
    query: str

    # Supervisor routing decision — which node to go to next
    # Values: "rag_agent" | "sql_agent" | "comparison_agent" |
    #         "trend_agent" | "recommendation_agent" | "END"
    next: str

    # A2A chain — each specialist appends its name on execution
    agents_called: List[str]

    # Results written by each specialist agent
    rag_result: str
    sql_result: str
    comparison_result: str
    trend_result: str
    recommendation_result: str

    # Final synthesized answer — written by supervisor when next = "END"
    final_answer: str

    # Wall-clock seconds for the full graph run
    time_taken: float

    # Guardrail result — False means query was rejected before supervisor
    guardrail_passed: bool

    # MCP tool calls made during agent execution (tracked per tool invocation)
    mcp_tools_called: List[str]
