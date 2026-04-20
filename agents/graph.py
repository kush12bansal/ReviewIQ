import time
from langsmith import traceable
from langgraph.graph import StateGraph, START, END

from agents.state import ReviewIQState
from agents.guardrails import check_topic_relevance, check_ethical, ensure_answer
from agents.tools.mcp_tools import get_mcp_calls, clear_mcp_calls
from agents.supervisor import run_supervisor
from agents.rag_agent import ask_rag_agent
from agents.sql_agent import ask_sql_agent
from agents.comparison_agent import ask_comparison_agent
from agents.trend_agent import ask_trend_agent
from agents.recommendation_agent import ask_recommendation_agent


# ── Node functions ────────────────────────────────────────────────────────────

def guardrail_node(state: ReviewIQState) -> dict:
    """Runs topic relevance + ethical checks before any agent is invoked."""
    query = state["query"]

    is_safe, rejection = check_ethical(query)
    if not is_safe:
        return {"guardrail_passed": False, "final_answer": rejection}

    is_relevant, rejection = check_topic_relevance(query)
    if not is_relevant:
        return {"guardrail_passed": False, "final_answer": rejection}

    return {"guardrail_passed": True}


def _route_guardrail(state: ReviewIQState) -> str:
    return "supervisor" if state.get("guardrail_passed", True) else END


def supervisor_node(state: ReviewIQState) -> dict:
    """Calls supervisor LLM to decide next agent or END."""
    decision = run_supervisor(state)
    update: dict = {"next": decision.next_agent}
    if decision.next_agent == "END" and decision.final_answer:
        update["final_answer"] = decision.final_answer
    return update


def rag_agent_node(state: ReviewIQState) -> dict:
    """Runs RAG specialist, writes result to state."""
    result        = ask_rag_agent(state["query"])
    agents_called = list(state.get("agents_called") or []) + ["rag_agent"]
    return {"rag_result": result, "agents_called": agents_called}


def sql_agent_node(state: ReviewIQState) -> dict:
    """Runs SQL specialist, writes result to state."""
    result        = ask_sql_agent(state["query"])
    agents_called = list(state.get("agents_called") or []) + ["sql_agent"]
    return {"sql_result": result, "agents_called": agents_called}


def comparison_agent_node(state: ReviewIQState) -> dict:
    """Runs comparison specialist, writes result to state."""
    clear_mcp_calls()
    result        = ask_comparison_agent(state["query"])
    agents_called = list(state.get("agents_called") or []) + ["comparison_agent"]
    mcp_calls     = list(state.get("mcp_tools_called") or []) + get_mcp_calls()
    return {"comparison_result": result, "agents_called": agents_called, "mcp_tools_called": mcp_calls}


def trend_agent_node(state: ReviewIQState) -> dict:
    """Runs trend specialist, writes result to state."""
    clear_mcp_calls()
    result        = ask_trend_agent(state["query"])
    agents_called = list(state.get("agents_called") or []) + ["trend_agent"]
    mcp_calls     = list(state.get("mcp_tools_called") or []) + get_mcp_calls()
    return {"trend_result": result, "agents_called": agents_called, "mcp_tools_called": mcp_calls}


def recommendation_agent_node(state: ReviewIQState) -> dict:
    """Runs recommendation specialist, writes result to state."""
    clear_mcp_calls()
    result        = ask_recommendation_agent(state["query"])
    agents_called = list(state.get("agents_called") or []) + ["recommendation_agent"]
    mcp_calls     = list(state.get("mcp_tools_called") or []) + get_mcp_calls()
    return {"recommendation_result": result, "agents_called": agents_called, "mcp_tools_called": mcp_calls}


# ── Routing function ──────────────────────────────────────────────────────────

def _route(state: ReviewIQState) -> str:
    return state.get("next", "END")


# ── Build and compile the StateGraph ─────────────────────────────────────────

def _build_graph():
    builder = StateGraph(ReviewIQState)

    builder.add_node("guardrail",             guardrail_node)
    builder.add_node("supervisor",            supervisor_node)
    builder.add_node("rag_agent",             rag_agent_node)
    builder.add_node("sql_agent",             sql_agent_node)
    builder.add_node("comparison_agent",      comparison_agent_node)
    builder.add_node("trend_agent",           trend_agent_node)
    builder.add_node("recommendation_agent",  recommendation_agent_node)

    builder.add_edge(START, "guardrail")
    builder.add_conditional_edges(
        "guardrail", _route_guardrail,
        {"supervisor": "supervisor", END: END}
    )

    builder.add_conditional_edges(
        "supervisor",
        _route,
        {
            "rag_agent":             "rag_agent",
            "sql_agent":             "sql_agent",
            "comparison_agent":      "comparison_agent",
            "trend_agent":           "trend_agent",
            "recommendation_agent":  "recommendation_agent",
            "END":                   END,
        },
    )

    builder.add_edge("rag_agent",             "supervisor")
    builder.add_edge("sql_agent",             "supervisor")
    builder.add_edge("comparison_agent",      "supervisor")
    builder.add_edge("trend_agent",           "supervisor")
    builder.add_edge("recommendation_agent",  "supervisor")

    return builder.compile()


_graph = _build_graph()


# ── Public entry point ────────────────────────────────────────────────────────

@traceable(name="ReviewIQ.ask", run_type="chain")
def ask(question: str) -> dict:
    """
    Main entry point. Runs the full multi-agent graph for a user question.

    Returns:
        answer:           final synthesized response
        agents_called:    A2A chain (which specialists were invoked)
        mcp_tools_called: MCP tools used across all agents
        guardrail_passed: whether the query passed guardrails
        time_taken:       wall-clock seconds
    """
    start = time.time()

    initial_state: dict = {
        "query":                  question,
        "messages":               [],
        "agents_called":          [],
        "mcp_tools_called":       [],
        "next":                   "",
        "rag_result":             "",
        "sql_result":             "",
        "comparison_result":      "",
        "trend_result":           "",
        "recommendation_result":  "",
        "final_answer":           "",
        "time_taken":             0.0,
        "guardrail_passed":       True,
    }

    result = _graph.invoke(initial_state)

    return {
        "answer":            ensure_answer(result.get("final_answer", "")),
        "agents_called":     result.get("agents_called", []),
        "mcp_tools_called":  result.get("mcp_tools_called", []),
        "guardrail_passed":  result.get("guardrail_passed", True),
        "time_taken":        round(time.time() - start, 2),
    }
