import asyncio
import sqlite3
from typing import List
from fastapi import APIRouter

from api.models import HealthResponse, AgentInfo, StatsResponse, HistoryEntry
from api.history import get_history, clear_history
from config.settings import settings
import chromadb
from chromadb.config import Settings as ChromaSettings

router = APIRouter(tags=["utility"])

_AGENTS: List[AgentInfo] = [
    AgentInfo(
        name="rag_agent",
        description="Searches customer reviews for opinions, sentiment, pros/cons, and verdict.",
        example="What do customers say about Sony noise-cancelling headphones?",
    ),
    AgentInfo(
        name="sql_agent",
        description="Queries the database for statistics, counts, averages, prices, and product listings.",
        example="How many verified reviews are there in the Electronics category?",
    ),
    AgentInfo(
        name="comparison_agent",
        description="Compares two or more products side-by-side using both stats and customer reviews.",
        example="Compare Apple AirPods vs Sony WH-1000XM5.",
    ),
    AgentInfo(
        name="trend_agent",
        description="Analyzes how ratings or review volumes have changed over time.",
        example="How have laptop ratings changed from 2020 to 2023?",
    ),
    AgentInfo(
        name="recommendation_agent",
        description="Recommends the best products based on price, use case, or category.",
        example="What are the best Bluetooth speakers under $50?",
    ),
]


def _health_check() -> HealthResponse:
    db_status = "connected"
    chroma_status = "connected"

    try:
        conn = sqlite3.connect(settings.SQLITE_DB_PATH)
        conn.execute("SELECT 1 FROM reviews LIMIT 1").fetchone()
        conn.close()
    except Exception:
        db_status = "error"

    try:
        client = chromadb.PersistentClient(
            path=settings.CHROMA_STORE_PATH,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        client.heartbeat()
    except Exception:
        chroma_status = "error"

    overall = "ok" if db_status == "connected" and chroma_status == "connected" else "degraded"
    return HealthResponse(status=overall, db=db_status, chroma=chroma_status)


def _get_stats() -> StatsResponse:
    conn = sqlite3.connect(settings.SQLITE_DB_PATH)
    total_reviews    = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    total_products   = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    total_categories = conn.execute("SELECT COUNT(DISTINCT main_category) FROM products").fetchone()[0]
    date_start, date_end = conn.execute(
        "SELECT MIN(review_timestamp), MAX(review_timestamp) FROM reviews"
    ).fetchone()
    conn.close()
    return StatsResponse(
        total_reviews=total_reviews,
        total_products=total_products,
        total_categories=total_categories,
        date_range_start=str(date_start)[:10],
        date_range_end=str(date_end)[:10],
    )


@router.get("/health", response_model=HealthResponse)
async def health():
    return await asyncio.to_thread(_health_check)


@router.get("/agents", response_model=List[AgentInfo])
async def list_agents():
    return _AGENTS


@router.get("/stats", response_model=StatsResponse)
async def stats():
    return await asyncio.to_thread(_get_stats)


@router.get("/history", response_model=List[HistoryEntry])
async def history():
    return get_history()


@router.delete("/history", status_code=204)
async def delete_history():
    clear_history()
