import threading
from typing import Any, Optional
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from config.settings import settings
from agents.tools.mcp_tools import query_database

_agent: Optional[Any] = None
_lock  = threading.Lock()

_SYSTEM_PROMPT = SystemMessage(content="""You are the ReviewIQ trend analysis specialist.
Your job is to analyze how product ratings, review volumes, or sentiment have changed over time.

You have one tool: query_database.

The reviews table has a review_timestamp column (Unix timestamp in milliseconds).
Convert it using: strftime('%Y-%m', datetime(review_timestamp/1000, 'unixepoch'))

Always follow this approach:
1. Query monthly or yearly aggregates — GROUP BY time period
2. Calculate average ratings, review counts, or trends per period
3. Order results chronologically (ASC)
4. Identify the trend direction: improving / declining / stable

Return your answer with:
- A summary of the trend (improving/declining/stable)
- Key data points (e.g. rating in Jan 2023 vs Dec 2023)
- The time range covered
- A clear chart-friendly data format when possible:
  [{"period": "2023-01", "avg_rating": 4.2, "review_count": 150}, ...]""")


def get_trend_agent():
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
                    tools=[query_database],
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


def ask_trend_agent(query: str) -> str:
    agent = get_trend_agent()
    try:
        result   = agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            config=_ISOLATED_CONFIG,
        )
        messages = result.get("messages", [])
        for msg in reversed(messages):
            if hasattr(msg, "content") and msg.content:
                if not (hasattr(msg, "tool_calls") and msg.tool_calls):
                    return msg.content.strip()
        return "No answer from trend agent."
    except Exception as exc:
        answer = _extract_failed_generation(exc)
        if answer:
            return answer
        raise
