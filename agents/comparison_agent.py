"""
comparison_agent.py — Product comparison specialist agent.

Directly calls query_database and search_reviews via MCP tools.
Combines results in a single structured LLM call.
"""

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from config.settings import settings
from agents.tools.mcp_tools import query_database, search_reviews

_MAX_TOOL_LEN = 1500

_SYSTEM_PROMPT = """You are the ReviewIQ comparison specialist.
Given SQL stats and customer review summaries for two or more products,
produce a structured side-by-side comparison.

Return your answer in this format:
| Feature      | Product A   | Product B   |
|--------------|-------------|-------------|
| Avg Rating   | X.X / 5     | X.X / 5     |
| Price        | $XX         | $XX         |
| Review Count | XXXX        | XXXX        |
| Pros         | ...         | ...         |
| Cons         | ...         | ...         |
| Verdict      | ...         | ...         |

End with a clear recommendation of which product to buy and why."""


def ask_comparison_agent(query: str) -> str:
    sql_result = query_database.invoke(query)[:_MAX_TOOL_LEN]
    rag_result = search_reviews.invoke(query)[:_MAX_TOOL_LEN]

    context = (
        f"User query: {query}\n\n"
        f"Database stats:\n{sql_result}\n\n"
        f"Customer reviews:\n{rag_result}"
    )

    llm      = ChatNVIDIA(model=settings.QWEN_MODEL, temperature=0.1, api_key=settings.QWEN_API_KEY)
    response = llm.invoke([
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=context),
    ])
    return response.content.strip() or "No answer from comparison agent."
