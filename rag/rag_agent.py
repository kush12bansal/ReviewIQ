"""
rag_agent.py — Full RAG pipeline for opinion-based queries.

Flow:
  user question
      → extract metadata filters (rule-based, no LLM call)
      → retrieve top-20 reviews from ChromaDB (BGE semantic search)
      → rerank to top-5 (BGE cross-encoder)
      → build structured prompt
      → NVIDIA LLM generates Pros / Cons / Verdict answer

Entry point: ask_rag_agent(question)
"""

import threading

from langchain_core.messages import HumanMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from config.settings import settings
from rag.retrieval.retriever import ChromaRetriever, extract_filters
from rag.retrieval.reranker import rerank
from rag.prompts.rag_prompt import build_rag_prompt

_FALLBACK       = "I could not find sufficient reviews to answer this question."
_RETRIEVAL_K    = 20   # retrieve this many, then rerank down to _TOP_N
_TOP_N          = 5    # keep this many after reranking for generation

# Singleton retriever — loaded once, reused across all queries
_retriever      = None
_retriever_lock = threading.Lock()


def _get_retriever() -> ChromaRetriever:
    global _retriever
    if _retriever is None:
        with _retriever_lock:
            if _retriever is None:
                _retriever = ChromaRetriever(k=_RETRIEVAL_K)
    return _retriever


def _get_llm() -> ChatNVIDIA:
    return ChatNVIDIA(
        model=settings.QWEN_MODEL,
        temperature=0.1,
        api_key=settings.QWEN_API_KEY,
    )


def ask_rag_agent(question: str) -> str:
    """
    Answer an opinion-based question about Amazon products using RAG.

    Args:
        question: Natural language question from the user.

    Returns:
        Structured answer with Pros, Cons, and Verdict,
        or fallback message if no relevant reviews found.
    """
    # Step 1 — Extract metadata filters from the question (fast, no LLM call)
    filters = extract_filters(question)

    # Step 2 — Retrieve top-20 semantically relevant reviews
    retriever = _get_retriever()
    docs      = retriever.retrieve(question, filters=filters)

    if not docs:
        return _FALLBACK

    # Step 3 — Rerank to top-5 (cross-encoder reads query + doc together)
    top_docs = rerank(question, docs, top_n=_TOP_N)

    if not top_docs:
        return _FALLBACK

    # Step 4 — Build structured prompt with retrieved reviews as context
    prompt = build_rag_prompt(question, top_docs)

    # Step 5 — Generate answer with NVIDIA LLM
    llm      = _get_llm()
    response = llm.invoke([HumanMessage(content=prompt)])
    answer   = response.content.strip()

    return answer or _FALLBACK
