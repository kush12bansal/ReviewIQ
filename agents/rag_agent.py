"""
rag_agent.py — RAG specialist agent.

Uses create_agent with an isolated RunnableConfig to prevent
parent LangGraph context from bleeding into the nested agent.
"""

import threading
from typing import Any, Optional
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from config.settings import settings
from agents.tools.rag_tool import search_reviews

_agent: Optional[Any] = None
_lock  = threading.Lock()

_SYSTEM_PROMPT = SystemMessage(content="""You are the ReviewIQ RAG specialist.
Your only job is to search Amazon customer reviews and extract meaningful insights.

You have one tool: search_reviews.

Use it to answer questions about:
- Customer opinions and sentiment about products
- Pros and cons of specific products or categories
- Whether a product is worth buying (verdict)
- Common complaints or praise
- Real customer experiences

Always call search_reviews with a clear, specific query.
Base your answer strictly on the review results — do not fabricate.
Return a well-structured answer with Pros, Cons, and Verdict when relevant.""")


def get_rag_agent() -> Any:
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
                    tools=[search_reviews],
                    system_prompt=_SYSTEM_PROMPT,
                )
    return _agent


def _extract_failed_generation(exc: Exception) -> str:
    """Groq rejects free-text in tool-calling turns; the answer is in failed_generation."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        return body.get("error", {}).get("failed_generation", "").strip()
    import re
    m = re.search(r"'failed_generation':\s*'(.*?)'(?=\s*\})", str(exc), re.DOTALL)
    return m.group(1).strip() if m else ""


def ask_rag_agent(query: str) -> str:
    agent  = get_rag_agent()
    config = RunnableConfig(recursion_limit=25, configurable={})
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            config=config,
        )
        messages = result.get("messages", [])
        for msg in reversed(messages):
            if hasattr(msg, "content") and msg.content:
                if not (hasattr(msg, "tool_calls") and msg.tool_calls):
                    return msg.content.strip()
        return "No answer from RAG agent."
    except Exception as exc:
        answer = _extract_failed_generation(exc)
        if answer:
            return answer
        raise
