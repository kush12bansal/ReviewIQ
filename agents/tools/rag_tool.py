"""
rag_tool.py — RAG pipeline exposed as a LangChain tool.

The RAG agent calls this tool to search customer reviews
and get opinion-based answers (Pros / Cons / Verdict).
"""

from langchain_core.tools import tool
from rag.retrieval.retriever import ChromaRetriever, extract_filters
from rag.retrieval.reranker import rerank
from rag.prompts.rag_prompt import build_rag_prompt
from langchain_core.messages import HumanMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from config.settings import settings
import threading

_retriever      = None
_retriever_lock = threading.Lock()
_RETRIEVAL_K    = 20
_TOP_N          = 5


def _get_retriever() -> ChromaRetriever:
    global _retriever
    if _retriever is None:
        with _retriever_lock:
            if _retriever is None:
                _retriever = ChromaRetriever(k=_RETRIEVAL_K)
    return _retriever


@tool
def search_reviews(query: str) -> str:
    """
    Search Amazon customer reviews to answer opinion-based questions.
    Use this tool when the user asks about:
    - What customers think or say about a product/category
    - Pros and cons of products
    - Whether a product is worth buying
    - Common complaints or praise
    - Sentiment or experience with products

    Args:
        query: Natural language question about product opinions or reviews.

    Returns:
        Structured answer with Pros, Cons, and Verdict based on real reviews.
    """
    try:
        filters   = extract_filters(query)
        retriever = _get_retriever()
        docs      = retriever.retrieve(query, filters=filters)

        if not docs:
            return "No relevant reviews found for this query."

        top_docs = rerank(query, docs, top_n=_TOP_N)
        if not top_docs:
            return "No relevant reviews found after filtering."

        prompt = build_rag_prompt(query, top_docs)
        llm    = ChatNVIDIA(
            model=settings.QWEN_MODEL,
            temperature=0.1,
            api_key=settings.QWEN_API_KEY,
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content.strip() or "Could not generate answer from reviews."

    except Exception as e:
        return f"RAG search failed: {str(e)}"
