import threading
import time

from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from langchain_core.runnables.config import RunnableConfig

from db.db_connection import get_sql_database
from tools.sql_tools import get_sql_llm, get_sql_tools
from prompts.sql_prompt import get_sql_system_prompt

_FALLBACK = "I could not find this information in the database."
_BACKOFF_DELAYS = [5, 10, 20]

_agent = None
_lock = threading.Lock()


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc)
    return "429" in msg or "Too Many Requests" in msg.lower()


_ISOLATED_CONFIG = RunnableConfig(recursion_limit=25, configurable={})


def _extract_failed_generation(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        return body.get("error", {}).get("failed_generation", "").strip()
    import re
    m = re.search(r"'failed_generation':\s*'(.*?)'(?=\s*\})", str(exc), re.DOTALL)
    return m.group(1).strip() if m else ""


def _invoke(agent, question: str) -> str:
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config=_ISOLATED_CONFIG,
        )
        messages = result.get("messages", [])
        if not messages:
            return _FALLBACK
        return getattr(messages[-1], "content", "").strip() or _FALLBACK
    except Exception as exc:
        answer = _extract_failed_generation(exc)
        if answer:
            return answer
        raise


def get_sql_agent():
    global _agent
    if _agent is None:
        with _lock:
            if _agent is None:  # double-checked locking
                db = get_sql_database()
                llm = get_sql_llm()
                system_prompt = SystemMessage(content=get_sql_system_prompt(db))
                _agent = create_agent(
                    model=llm,
                    tools=get_sql_tools(db=db, llm=llm),
                    system_prompt=system_prompt,
                )
    return _agent


def ask_sql_agent(question: str) -> str:
    agent = get_sql_agent()

    for delay in _BACKOFF_DELAYS:
        try:
            return _invoke(agent, question)
        except Exception as exc:
            if _is_rate_limit_error(exc):
                print(f"  [Rate limit] Waiting {delay}s before retry...")
                time.sleep(delay)
            else:
                raise

    return _invoke(agent, question)  # final attempt — exceptions propagate to caller
