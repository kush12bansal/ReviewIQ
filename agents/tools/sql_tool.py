"""
sql_tool.py — SQL agent exposed as a LangChain tool.

The SQL agent calls this tool to query the structured
SQLite database for statistics, counts, and rankings.
"""

from langchain_core.tools import tool
from agents.sql_agent import ask_sql_agent


@tool
def query_database(query: str) -> str:
    """
    Query the Amazon product database to answer data-driven questions.
    Use this tool when the user asks about:
    - Counts, averages, rankings, or statistics
    - How many reviews a product/category has
    - Average ratings of products or categories
    - Most reviewed or highest rated products
    - Price ranges or product listings
    - Verified vs unverified review counts
    - Year-wise or time-based trends

    Args:
        query: Natural language question about product data or statistics.

    Returns:
        Factual data retrieved directly from the database.
    """
    try:
        return ask_sql_agent(query)
    except Exception as e:
        return f"Database query failed: {str(e)}"
