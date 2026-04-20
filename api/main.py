import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes.ask import router as ask_router
from api.routes.utility import router as utility_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up all heavy components at startup so first query is fast
    await asyncio.to_thread(_warmup)
    yield


def _warmup():
    import logging
    log = logging.getLogger("reviewiq.warmup")
    log.info("Warming up RAG pipeline...")
    from agents.rag_agent import ask_rag_agent   # loads ChromaDB + embedding model
    log.info("Warming up SQL pipeline...")
    from agents.sql_agent import ask_sql_agent   # loads SQLite connection
    log.info("Warmup complete — all pipelines ready.")


app = FastAPI(
    title="ReviewIQ API",
    description="Multi-agent Amazon review intelligence system.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ask_router)
app.include_router(utility_router)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    msg = str(exc)
    if "429" in msg or "too many requests" in msg.lower():
        return JSONResponse(
            status_code=503,
            content={"error": "The AI service is temporarily rate-limited. Please try again in a moment."},
        )
    return JSONResponse(
        status_code=500,
        content={"error": "An unexpected error occurred. Please try again."},
    )
