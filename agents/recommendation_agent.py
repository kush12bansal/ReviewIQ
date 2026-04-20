"""
recommendation_agent.py — Product recommendation specialist agent.

Uses both query_database (SQL) and search_reviews (RAG).
Filters by price, rating, and category from SQL, then validates
with real customer sentiment from RAG before recommending.
Called by the Supervisor via A2A handoff.
"""

import threading
from typing import Any, Optional
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from config.settings import settings
from agents.tools.mcp_tools import query_database, search_reviews

_agent: Optional[Any] = None
_lock = threading.Lock()

_SYSTEM_PROMPT = SystemMessage(content="""You are the ReviewIQ recommendation specialist.
Your job is to recommend the best products based on user criteria like price, use case, or category.

You have two tools:
- query_database: filter products by price, rating, category, review count
- search_reviews: validate shortlisted products with real customer opinions

MANDATORY — you MUST call BOTH tools before giving any answer. Never skip either tool.

Step 1: Call query_database FIRST to get product stats (price, rating, review count).
Step 2: Call search_reviews SECOND to get real customer opinions on those products.
Step 3: Only after calling BOTH tools, combine the results and give your final answer.

If you give an answer without calling both tools, your response is invalid.

Return your answer in this format:
**Top Recommendations:**

1. [Product Name] — X.X/5 | $XX | XXXX reviews
   Why: [2-3 sentence justification from reviews]

2. [Product Name] — X.X/5 | $XX | XXXX reviews
   Why: [2-3 sentence justification from reviews]

**Best Pick:** [Product Name] — [One sentence on why it wins overall]""")


def get_recommendation_agent():
    global _agent
    if _agent is None:
        with _lock:
            if _agent is None:
                llm    = ChatNVIDIA(
                    model=settings.QWEN_MODEL,
                    temperature=0.1,
                    api_key=settings.QWEN_API_KEY,
                )
                _agent = create_agent(
                    model=llm,
                    tools=[query_database, search_reviews],
                    system_prompt=_SYSTEM_PROMPT,
                )
    return _agent


_ISOLATED_CONFIG = RunnableConfig(recursion_limit=25, configurable={})


def _extract_failed_generation(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        return body.get("error", {}).get("failed_generation", "").strip()
    import re
    m = re.search(r"'failed_generation':\s*'(.*?)'(?=\s*\})", str(exc), re.DOTALL)
    return m.group(1).strip() if m else ""


def ask_recommendation_agent(query: str) -> str:
    agent = get_recommendation_agent()
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            config=_ISOLATED_CONFIG,
        )
        messages = result.get("messages", [])
        for msg in reversed(messages):
            if hasattr(msg, "content") and msg.content:
                if not (hasattr(msg, "tool_calls") and msg.tool_calls):
                    return msg.content.strip()
        return "No answer from recommendation agent."
    except Exception as exc:
        answer = _extract_failed_generation(exc)
        if answer:
            return answer
        raise
