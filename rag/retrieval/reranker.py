import torch
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document

RERANKER_MODEL = "BAAI/bge-reranker-large"

# On CPU, loading both BGE-large embedder + reranker exhausts RAM and segfaults.
# Reranker is enabled only on GPU where both models fit comfortably.
_ON_GPU   = torch.cuda.is_available()
_reranker = None


def get_reranker() -> CrossEncoder:
    """Singleton cross-encoder — loads once, reused across calls."""
    global _reranker
    if _reranker is None:
        print(f"Loading reranker model '{RERANKER_MODEL}'...")
        _reranker = CrossEncoder(RERANKER_MODEL, max_length=512)
        print("  Reranker ready.")
    return _reranker


def rerank(
    query: str,
    documents: list[Document],
    top_n: int = 5,
) -> list[Document]:
    """
    Rerank documents using cross-encoder scores.
    On GPU: full cross-encoder reranking for best quality.
    On CPU: returns top_n by retriever cosine similarity (no reranker loaded).
    """
    if not documents:
        return []

    if len(documents) <= top_n:
        return documents

    if not _ON_GPU:
        return documents[:top_n]

    reranker = get_reranker()
    pairs  = [(query, doc.page_content) for doc in documents]
    scores = reranker.predict(pairs)

    scored = sorted(zip(scores, documents), key=lambda x: x[0], reverse=True)

    top_docs = []
    for score, doc in scored[:top_n]:
        doc.metadata["reranker_score"] = round(float(score), 4)
        top_docs.append(doc)

    return top_docs
