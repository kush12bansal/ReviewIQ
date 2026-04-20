import sys
import os
import threading
import argparse

# Parse args early to configure FastMCP properly
parser = argparse.ArgumentParser()
parser.add_argument("--transport", choices=["stdio", "sse"], default="stdio")
parser.add_argument("--port", type=int, default=8002)
parser.add_argument("--host", type=str, default="127.0.0.1")
_args, _ = parser.parse_known_args()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Load settings first — bootstraps LangSmith env vars before any LangChain import
from config.settings import settings  # noqa: E402
from mcp.server.fastmcp import FastMCP
from langsmith import traceable

# Configure FastMCP with host/port for SSE transport
mcp = FastMCP(
    "reviewiq-tools",
    host=_args.host,
    port=_args.port,
)

# Lock for thread safety
_lock = threading.Lock()


@mcp.tool()
@traceable(name="mcp_server.query_database", run_type="tool")
def query_database(query: str) -> str:
    """
    Query the Amazon product database to answer data-driven questions.
    Use for: counts, averages, rankings, statistics, prices, review volumes.

    Args:
        query: Natural language question about product data or statistics.

    Returns:
        Factual data retrieved directly from the database.
    """
    try:
        from agents.sql_agent import ask_sql_agent
        with _lock:
            result = ask_sql_agent(query)
        return result
    except Exception as e:
        return f"Database query failed: {str(e)}"


@mcp.tool()
@traceable(name="mcp_server.search_reviews", run_type="tool")
def search_reviews(query: str) -> str:
    """
    Search Amazon customer reviews to answer opinion-based questions.
    Use for: sentiment, pros/cons, customer opinions, product verdicts.

    Args:
        query: Natural language question about product opinions or reviews.

    Returns:
        Structured answer with Pros, Cons, and Verdict based on real reviews.
    """
    try:
        from agents.rag_agent import ask_rag_agent
        with _lock:
            result = ask_rag_agent(query)
        return result
    except Exception as e:
        return f"RAG search failed: {str(e)}"


if __name__ == "__main__":
    if _args.transport == "sse":
        # HTTP/SSE transport for long-running tools
        print(f"Starting MCP SSE server on http://{_args.host}:{_args.port}")
        print(f"SSE endpoint: http://{_args.host}:{_args.port}/sse")
        mcp.run(transport="sse")
    else:
        # stdio transport (may timeout on long operations)
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, line_buffering=True)
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, line_buffering=True)
        mcp.run(transport="stdio")
