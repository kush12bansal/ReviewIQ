"""
MCP Client for ReviewIQ.

Connects to the MCP SSE server and invokes tools.
Uses langchain-mcp-adapters with proper timeout configuration.
"""

import asyncio
import os
import threading
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

_MCP_SSE_URL = os.getenv("MCP_SSE_URL", "http://127.0.0.1:8002/sse")

# SSE connection config with extended timeouts for long-running LLM operations
_MCP_CONFIG = {
    "reviewiq": {
        "transport": "sse",
        "url": _MCP_SSE_URL,
        "timeout": 500.0,           # Connection timeout
        "sse_read_timeout": 500.0,  # SSE read timeout for long operations
    }
}


async def run_with_mcp_tool(tool_name: str, query: str) -> str:
    """Connect to MCP SSE server, invoke a tool, return result."""
    client = MultiServerMCPClient(_MCP_CONFIG)
    async with client.session("reviewiq") as session:
        tools = await load_mcp_tools(session)
        tool = next((t for t in tools if t.name == tool_name), None)
        if tool is None:
            available = [t.name for t in tools]
            return f"Tool '{tool_name}' not found. Available: {available}"
        
        # Invoke the tool
        result = await tool.ainvoke({"query": query})
        
        # Handle different result formats
        if isinstance(result, list):
            # MCP returns list of content blocks
            texts = [item.get("text", str(item)) for item in result if isinstance(item, dict)]
            return "\n".join(texts) if texts else str(result)
        return str(result)


def call_mcp_tool(tool_name: str, query: str) -> str:
    """
    Sync wrapper — safe to call from both sync and async contexts.
    Runs in a dedicated thread with its own event loop to avoid
    'event loop already running' errors inside LangGraph.
    """
    result_holder = []
    error_holder = []

    def _run():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result_holder.append(
                loop.run_until_complete(
                    asyncio.wait_for(run_with_mcp_tool(tool_name, query), timeout=300)
                )
            )
        except asyncio.TimeoutError:
            error_holder.append(TimeoutError(f"MCP tool '{tool_name}' timed out after 300s"))
        except Exception as e:
            error_holder.append(e)
        finally:
            loop.close()

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=310)  # Slightly longer than async timeout

    if error_holder:
        raise error_holder[0]
    if not result_holder:
        raise TimeoutError(f"MCP tool '{tool_name}' thread timed out")
    return result_holder[0]
