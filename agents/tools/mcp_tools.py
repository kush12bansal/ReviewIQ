"""
mcp_tools.py — MCP tools used by comparison, trend, and recommendation agents.

These tools call the MCP server to execute query_database and search_reviews.
"""

import threading
from langchain_core.tools import tool
from langsmith import traceable
from agents.mcp.client import call_mcp_tool

_lock: threading.Lock = threading.Lock()
_calls: list[str] = []


def get_mcp_calls() -> list[str]:
    with _lock:
        return list(_calls)


def clear_mcp_calls():
    with _lock:
        _calls.clear()


def _track(name: str):
    with _lock:
        _calls.append(name)


@tool
@traceable(name="mcp.query_database", run_type="tool")
def query_database(query: str) -> str:
    """
    Query the Amazon product database to answer data-driven questions.
    Use for: counts, averages, rankings, statistics, prices, review volumes.

    Args:
        query: Natural language question about product data or statistics.

    Returns:
        Factual data retrieved directly from the database.
    """
    _track("query_database")
    return call_mcp_tool("query_database", query)


@tool
@traceable(name="mcp.search_reviews", run_type="tool")
def search_reviews(query: str) -> str:
    """
    Search Amazon customer reviews to answer opinion-based questions.
    Use for: sentiment, pros/cons, customer opinions, product verdicts.

    Args:
        query: Natural language question about product opinions or reviews.

    Returns:
        Structured answer with Pros, Cons, and Verdict based on real reviews.
    """
    _track("search_reviews")
    return call_mcp_tool("search_reviews", query)
