"""
Test MCP SSE server + client.

Start the MCP server first in a separate terminal:
    PYTHONPATH=. python agents/mcp/server.py --transport sse --port 8002
"""

import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

_MCP_SSE_URL = "http://127.0.0.1:8002/sse"


async def main():
    print("Connecting to MCP SSE server...")

    client = MultiServerMCPClient({
        "reviewiq": {
            "url":       _MCP_SSE_URL,
            "transport": "sse",
        }
    })

    async with client.session("reviewiq") as session:
        tools = await load_mcp_tools(session)
        print(f"Loaded {len(tools)} tools: {[t.name for t in tools]}")

        # Test query_database
        print("\nTesting query_database...")
        sql_tool = next((t for t in tools if t.name == "query_database"), None)
        if sql_tool:
            result = await sql_tool.ainvoke({"query": "How many reviews are there in total?"})
            if isinstance(result, list):
                print(f"  Result: {result[0].get('text', result)}")
            else:
                print(f"  Result: {result}")
        else:
            print("  NOT FOUND")

        # Test search_reviews
        print("\nTesting search_reviews...")
        rag_tool = next((t for t in tools if t.name == "search_reviews"), None)
        if rag_tool:
            result = await rag_tool.ainvoke({"query": "What do customers say about headphones?"})
            if isinstance(result, list):
                print(f"  Result: {result[0].get('text', str(result))[:300]}...")
            else:
                print(f"  Result: {str(result)[:300]}...")
        else:
            print("  NOT FOUND")

        print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
