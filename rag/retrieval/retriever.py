"""
retriever.py — Semantic search over ChromaDB using BGE embeddings.

Embeds the user query with BGE-large (same model used during ingestion),
then searches ChromaDB using those embeddings directly — bypassing
ChromaDB's default MiniLM model entirely.

Supports metadata filters: category, rating range, price range, verified only.
Returns top-k Document objects for reranking.
"""

from dataclasses import dataclass
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document

from config.settings import settings
from rag.embeddings.embedder import get_embedder

COLLECTION_NAME = "reviews"


@dataclass
class RetrievalFilter:
    """
    Optional filters applied before vector search.
    Only fields that are set get added to the ChromaDB where clause.
    """
    main_category:    Optional[str]   = None   # e.g. "Electronics"
    min_rating:       Optional[float] = None   # e.g. 4.0
    max_rating:       Optional[float] = None   # e.g. 2.0
    min_price:        Optional[float] = None   # e.g. 20.0
    max_price:        Optional[float] = None   # e.g. 50.0
    verified_only:    bool            = False
    min_helpful_vote: Optional[int]   = None   # e.g. 5


def _build_where(f: RetrievalFilter) -> Optional[dict]:
    """
    Convert RetrievalFilter into a ChromaDB where clause.
    ChromaDB uses $and / $or operators for combining conditions.
    Returns None if no filters are set (no filtering applied).
    """
    conditions = []

    if f.main_category:
        conditions.append({
            "main_category": {"$eq": f.main_category}
        })
    if f.min_rating is not None:
        conditions.append({"rating": {"$gte": f.min_rating}})
    if f.max_rating is not None:
        conditions.append({"rating": {"$lte": f.max_rating}})
    if f.min_price is not None:
        conditions.append({"price": {"$gte": f.min_price}})
    if f.max_price is not None:
        # Also exclude price=0.0 (nulls stored as 0 — no-price items)
        conditions.append({"price": {"$lte": f.max_price}})
        conditions.append({"price": {"$gt": 0.0}})
        # Exclude gift cards — they match price queries but are not real products
        if not f.main_category:
            conditions.append({"main_category": {"$ne": "Gift Cards"}})
    if f.verified_only:
        conditions.append({"verified_purchase": {"$eq": True}})
    if f.min_helpful_vote is not None:
        conditions.append({"helpful_vote": {"$gte": f.min_helpful_vote}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


class ChromaRetriever:
    """
    Retrieves relevant reviews from ChromaDB using BGE embeddings.
    Singleton client — connects once and reuses the connection.
    """

    def __init__(self, k: int = 20):
        self.k        = k
        self.embedder = get_embedder()
        self._client  = chromadb.PersistentClient(
            path=settings.CHROMA_STORE_PATH,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_collection(name=COLLECTION_NAME)

    def retrieve(
        self,
        query: str,
        filters: Optional[RetrievalFilter] = None,
    ) -> list[Document]:
        """
        Embed the query with BGE and search ChromaDB.

        Args:
            query:   Natural language question from the user.
            filters: Optional metadata filters to narrow results.

        Returns:
            List of up to k Document objects sorted by relevance.
        """
        # Embed query with the same BGE model used during ingestion
        query_embedding = self.embedder.embed_query(query)

        where       = _build_where(filters) if filters else None
        total_docs  = self._collection.count()

        def _query(where_clause):
            return self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(self.k, total_docs),
                include=["documents", "metadatas", "distances"],
                where=where_clause,
            )

        results = _query(where)

        # If filters produced 0 results, retry without filters
        # (small dataset or rare category — don't return empty to user)
        if not results["documents"][0] and where is not None:
            results = _query(None)

        documents = []
        for doc_text, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            score = round(1 - distance, 4)
            documents.append(Document(
                page_content=doc_text,
                metadata={**metadata, "relevance_score": score},
            ))

        return documents


# ── Filter extraction from natural language ───────────────────────────────────

def extract_filters(query: str) -> RetrievalFilter:
    """
    Rule-based extraction of metadata filters from a user query.
    Fast and deterministic — no LLM call needed.
    """
    import re
    q = query.lower()
    f = RetrievalFilter()

    # Category detection — values must exactly match main_category in the database
    CATEGORY_MAP = {
        "electronics":   "All Electronics",
        "beauty":        "All Beauty",
        "premium beauty":"Premium Beauty",
        "fashion":       "AMAZON FASHION",
        "sports":        "Sports & Outdoors",
        "home audio":    "Home Audio & Theater",
        "home":          "Tools & Home Improvement",
        "toys":          "Toys & Games",
        "books":         "Books",
        "health":        "Health & Personal Care",
        "automotive":    "Automotive",
        "computers":     "Computers",
        "camera":        "Camera & Photo",
        "phone":         "Cell Phones & Accessories",
        "grocery":       "Grocery",
        "pet":           "Pet Supplies",
        "office":        "Office Products",
        "music":         "Musical Instruments",
        "garden":        "Patio, Lawn and Garden",
        "video games":   "Video Games",
        "movies":        "Movies & TV",
        "baby":          "Baby",
        "software":      "Software",
        "appliances":    "Appliances",
        "arts":          "Arts, Crafts & Sewing",
    }
    # Check longer keywords first to avoid "home" matching before "home audio"
    for keyword in sorted(CATEGORY_MAP, key=len, reverse=True):
        if keyword in q:
            f.main_category = CATEGORY_MAP[keyword]
            break

    # Price range — "under $50", "below $30", "over $100", "above $200"
    under = re.search(r"(under|below|less than|cheaper than)\s*\$?(\d+)", q)
    over  = re.search(r"(over|above|more than|greater than)\s*\$?(\d+)", q)
    if under:
        f.max_price = float(under.group(2))
    if over:
        f.min_price = float(over.group(2))

    # Rating filter
    if any(w in q for w in ["positive", "good review", "highly rated", "best rated"]):
        f.min_rating = 4.0
    elif any(w in q for w in ["negative", "bad review", "complaint", "dislike", "worst", "poor"]):
        f.max_rating = 2.0

    # Verified purchase filter
    if "verified" in q:
        f.verified_only = True

    # Helpful reviews filter
    if any(w in q for w in ["most helpful", "helpful review", "top review"]):
        f.min_helpful_vote = 5

    return f
