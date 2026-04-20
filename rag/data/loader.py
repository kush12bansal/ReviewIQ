"""
loader.py — Load and clean merged_data1.csv for RAG ingestion.

Produces LangChain Document objects where:
  - page_content : rich text combining product + review fields (what gets embedded)
  - metadata     : structured fields used for ChromaDB filtering during retrieval
"""

import pandas as pd
from langchain_core.documents import Document
from config.settings import settings

# Reviews longer than this get truncated — BGE model limit is ~512 tokens (~400 words)
MAX_REVIEW_CHARS = 1500

REQUIRED_COLS = [
    "parent_asin",
    "product_title",
    "main_category",
    "category",
    "price",
    "average_rating",
    "rating_number",
    "review_title",
    "review_text",
    "rating",
    "helpful_vote",
    "verified_purchase",
    "review_timestamp",
]


def _load_csv() -> pd.DataFrame:
    print(f"Loading CSV: {settings.CSV_PATH}")
    df = pd.read_csv(
        settings.CSV_PATH,
        usecols=REQUIRED_COLS,
        dtype=str,
        low_memory=False,
    )
    print(f"  Loaded {len(df):,} rows")
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    print("Cleaning...")

    # Drop rows missing core content
    df = df.dropna(subset=["review_text", "parent_asin"])
    df = df[df["review_text"].str.strip() != ""]

    # Fill text nulls
    df["review_title"]  = df["review_title"].fillna("").str.strip()
    df["product_title"] = df["product_title"].fillna("Unknown Product").str.strip()
    df["category"]      = df["category"].fillna("").str.strip()
    df["main_category"] = df["main_category"].fillna("").str.strip()

    # Numeric conversions
    df["price"]          = pd.to_numeric(df["price"],          errors="coerce").fillna(0.0)
    df["average_rating"] = pd.to_numeric(df["average_rating"], errors="coerce").fillna(0.0)
    df["rating_number"]  = pd.to_numeric(df["rating_number"],  errors="coerce").fillna(0.0)
    df["rating"]         = pd.to_numeric(df["rating"],         errors="coerce").clip(1, 5).fillna(3.0)
    df["helpful_vote"]   = pd.to_numeric(df["helpful_vote"],   errors="coerce").fillna(0).astype(int)

    # Normalize verified_purchase → 'True' or 'False'
    df["verified_purchase"] = (
        df["verified_purchase"]
        .astype(str).str.strip().str.capitalize()
    )
    df["verified_purchase"] = df["verified_purchase"].where(
        df["verified_purchase"].isin(["True", "False"]), "False"
    )

    # Truncate very long reviews — keeps first MAX_REVIEW_CHARS characters
    df["review_text"] = df["review_text"].str.slice(0, MAX_REVIEW_CHARS)

    # Remove duplicate reviews on same product
    df = df.drop_duplicates(subset=["parent_asin", "review_text"])
    df = df.reset_index(drop=True)

    print(f"  Clean rows: {len(df):,}")
    return df


def _build_page_content(row: pd.Series) -> str:
    """
    Build the rich text string that will be embedded.
    Combines product metadata + review content into one coherent block.
    Richer text = better semantic search quality.
    """
    price_str     = f"${row['price']:.2f}" if row["price"] > 0 else "Price not available"
    verified_str  = "Verified Purchase" if row["verified_purchase"] == "True" else "Unverified Purchase"
    rating_int    = int(float(row["rating"]))

    return (
        f"Product: {row['product_title']}\n"
        f"Category: {row['main_category']}\n"
        f"Price: {price_str}\n"
        f"Product Avg Rating: {row['average_rating']}/5\n"
        f"Review Rating: {rating_int}/5\n"
        f"Purchase Type: {verified_str}\n"
        f"Review Title: {row['review_title']}\n"
        f"Review: {row['review_text']}"
    )


def load_documents(sample: int = None) -> list[Document]:
    """
    Load, clean, and return a list of LangChain Documents.

    Args:
        sample: If set, return only this many documents (useful for testing).

    Returns:
        List of Document objects ready for embedding and ChromaDB ingestion.
    """
    df = _load_csv()
    df = _clean(df)

    if sample:
        df = df.sample(n=min(sample, len(df)), random_state=42).reset_index(drop=True)
        print(f"  Sampled {len(df):,} rows")

    print("Building documents...")
    documents = []
    for _, row in df.iterrows():
        documents.append(Document(
            page_content=_build_page_content(row),
            metadata={
                "parent_asin":       str(row["parent_asin"]),
                "product_title":     str(row["product_title"]),
                "main_category":     str(row["main_category"]),
                "category":          str(row["category"]),
                "price":             float(row["price"]),
                "rating":            float(row["rating"]),
                "verified_purchase": row["verified_purchase"] == "True",
                "helpful_vote":      int(row["helpful_vote"]),
                "review_timestamp":  str(row["review_timestamp"]),
            }
        ))

    print(f"  Built {len(documents):,} documents")
    return documents
