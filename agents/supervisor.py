"""
supervisor.py — Supervisor LLM logic for ReviewIQ.

Contains only the routing LLM logic:
  - RoutingDecision schema (structured output)
  - Context builder from current state
  - run_supervisor() — calls the LLM, returns routing decision

The node function (supervisor_node) lives in graph.py
alongside all other node functions.
"""

from dataclasses import dataclass, field
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from config.settings import settings
from agents.guardrails import max_calls_context

_VALID_AGENTS = {
    "rag_agent", "sql_agent", "comparison_agent",
    "trend_agent", "recommendation_agent", "END",
}


@dataclass
class RoutingDecision:
    next_agent: str = "END"
    final_answer: str = ""


# ── System prompt ─────────────────────────────────────────────────────────────

_PROMPT = """You are ReviewIQ, an AI orchestrator managing 5 specialist agents.

Available agents:
- rag_agent: customer opinions, sentiment, pros/cons, buy/avoid questions
- sql_agent: statistics, counts, averages, prices, product listings
- comparison_agent: compare two or more products side-by-side (handles SQL + RAG internally)
- trend_agent: how ratings or review volumes changed over time
- recommendation_agent: suggest best products by price, use case, or category

Routing rules:
1. Opinion/sentiment/worth buying/pros/cons → rag_agent
2. Stats/counts/averages/prices/ratings → sql_agent
3. Compare X vs Y → comparison_agent
4. Time-based trends → trend_agent
5. Best X for Y / recommend → recommendation_agent
6. Mixed question (stats AND opinions, e.g. "average rating AND worth buying") → call sql_agent first, then rag_agent
7. CRITICAL: If an agent appears in "Agents already called", you MUST NOT call it again — pick the next needed agent or END
8. Once every needed agent has been called, END with a synthesized final_answer using all available results. Include specific product names, ratings, prices and opinions from the agent results. Do not generate generic text — base your answer entirely on the data the agents returned.

Respond in this EXACT format. NEXT must be ONE agent only — never list two agents:
NEXT: <exactly one of: rag_agent | sql_agent | comparison_agent | trend_agent | recommendation_agent | END>
ANSWER: <full answer here if NEXT is END, can be multiple lines. Leave blank if not END>"""


# ── Context builder ───────────────────────────────────────────────────────────

def build_context(state: dict) -> str:
    parts = [f"User query: {state['query']}"]

    agents_called = state.get("agents_called", [])
    if agents_called:
        parts.append(f"Agents already called: {', '.join(agents_called)}")

    cap_warning = max_calls_context(agents_called)
    if cap_warning:
        parts.append(cap_warning)

    if state.get("rag_result"):
        parts.append(f"RAG Agent result:\n{state['rag_result']}")
    if state.get("sql_result"):
        parts.append(f"SQL Agent result:\n{state['sql_result']}")
    if state.get("comparison_result"):
        parts.append(f"Comparison Agent result:\n{state['comparison_result']}")
    if state.get("trend_result"):
        parts.append(f"Trend Agent result:\n{state['trend_result']}")
    if state.get("recommendation_result"):
        parts.append(f"Recommendation Agent result:\n{state['recommendation_result']}")

    return "\n\n".join(parts)


# ── LLM call ──────────────────────────────────────────────────────────────────

def run_supervisor(state: dict) -> RoutingDecision:
    """Calls the supervisor LLM, parses NEXT/ANSWER lines, returns routing decision."""
    llm      = ChatNVIDIA(model=settings.QWEN_MODEL, temperature=0, api_key=settings.QWEN_API_KEY)
    response = llm.invoke([
        SystemMessage(content=_PROMPT),
        HumanMessage(content=build_context(state)),
    ])

    next_agent   = "END"
    final_answer = ""
    answer_lines: list[str] = []
    in_answer    = False

    for line in response.content.splitlines():
        stripped = line.strip()
        if stripped.startswith("NEXT:"):
            in_answer = False
            raw = stripped[len("NEXT:"):].strip()
            for token in raw.replace(",", " ").split():
                if token in _VALID_AGENTS:
                    next_agent = token
                    break
        elif stripped.startswith("ANSWER:"):
            in_answer = True
            first = stripped[len("ANSWER:"):].strip()
            if first:
                answer_lines.append(first)
        elif in_answer:
            answer_lines.append(line)

    final_answer = "\n".join(answer_lines).strip()
    return RoutingDecision(next_agent=next_agent, final_answer=final_answer)
