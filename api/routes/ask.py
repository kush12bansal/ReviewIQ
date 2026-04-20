import asyncio
import time
from fastapi import APIRouter, HTTPException

from api.models import QueryRequest, AskResponse, DirectAskResponse
from api.history import add_entry
from agents.graph import ask
from agents.rag_agent import ask_rag_agent
from agents.sql_agent import ask_sql_agent
from agents.comparison_agent import ask_comparison_agent
from agents.trend_agent import ask_trend_agent
from agents.recommendation_agent import ask_recommendation_agent
from agents.guardrails import check_ethical, check_topic_relevance

router = APIRouter(prefix="/ask", tags=["ask"])


@router.post("", response_model=AskResponse)
async def ask_endpoint(body: QueryRequest):
    result = await asyncio.to_thread(ask, body.query)
    add_entry(body.query, result["answer"], result["agents_called"])
    return AskResponse(
        answer=result["answer"],
        agents_called=result["agents_called"],
        mcp_tools_called=result.get("mcp_tools_called", []),
        guardrail_passed=result["guardrail_passed"],
        time_taken=result["time_taken"],
    )


async def _direct(agent_fn, query: str) -> DirectAskResponse:
    """Run guardrails then call a specific agent directly."""
    is_safe, msg = check_ethical(query)
    if not is_safe:
        raise HTTPException(status_code=400, detail=msg)
    is_relevant, msg = check_topic_relevance(query)
    if not is_relevant:
        raise HTTPException(status_code=400, detail=msg)

    start = time.time()
    answer = await asyncio.to_thread(agent_fn, query)
    add_entry(query, answer, [agent_fn.__name__])
    return DirectAskResponse(answer=answer, time_taken=round(time.time() - start, 2))


@router.post("/rag", response_model=DirectAskResponse)
async def ask_rag(body: QueryRequest):
    return await _direct(ask_rag_agent, body.query)


@router.post("/sql", response_model=DirectAskResponse)
async def ask_sql(body: QueryRequest):
    return await _direct(ask_sql_agent, body.query)


@router.post("/compare", response_model=DirectAskResponse)
async def ask_compare(body: QueryRequest):
    return await _direct(ask_comparison_agent, body.query)


@router.post("/trend", response_model=DirectAskResponse)
async def ask_trend(body: QueryRequest):
    return await _direct(ask_trend_agent, body.query)


@router.post("/recommend", response_model=DirectAskResponse)
async def ask_recommend(body: QueryRequest):
    return await _direct(ask_recommendation_agent, body.query)
