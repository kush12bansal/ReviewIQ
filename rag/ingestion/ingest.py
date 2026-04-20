import argparse
import math
from pathlib import Path

import torch
import pandas as pd
import chromadb
from chromadb.config import Settings as ChromaSettings
from tqdm import tqdm

from config.settings import settings
from rag.embeddings.embedder import get_embedder

COLLECTION_NAME = "reviews"
MAX_REVIEW_CHARS = 1500

# Batch sizes — GPU gets much larger batches for throughput
_ON_GPU        = torch.cuda.is_available()
CSV_CHUNK_SIZE = 10_000 if _ON_GPU else 5_000   # rows read from CSV per chunk
EMBED_BATCH    = 512    if _ON_GPU else 64       # docs embedded per forward pass

REQUIRED_COLS = [
    "parent_asin", "product_title", "main_category", "category",
    "price", "average_rating", "review_title", "review_text",
    "rating", "helpful_vote", "verified_purchase", "review_timestamp",
]


# ── Cleaning ──────────────────────────────────────────────────────────────────

def _clean_chunk(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["review_text", "parent_asin"])
    df = df[df["review_text"].str.strip() != ""]

    df["review_title"]   = df["review_title"].fillna("").str.strip()
    df["product_title"]  = df["product_title"].fillna("Unknown Product").str.strip()
    df["category"]       = df["category"].fillna("").str.strip()
    df["main_category"]  = df["main_category"].fillna("").str.strip()
    df["price"]          = pd.to_numeric(df["price"],          errors="coerce").fillna(0.0)
    df["average_rating"] = pd.to_numeric(df["average_rating"], errors="coerce").fillna(0.0)
    df["rating"]         = pd.to_numeric(df["rating"],         errors="coerce").clip(1, 5).fillna(3.0)
    df["helpful_vote"]   = pd.to_numeric(df["helpful_vote"],   errors="coerce").fillna(0).astype(int)

    df["verified_purchase"] = (
        df["verified_purchase"].astype(str).str.strip().str.capitalize()
    )
    df["verified_purchase"] = df["verified_purchase"].where(
        df["verified_purchase"].isin(["True", "False"]), "False"
    )

    df["review_text"] = df["review_text"].str.slice(0, MAX_REVIEW_CHARS)
    df = df.drop_duplicates(subset=["parent_asin", "review_text"])
    return df.reset_index(drop=True)


def _build_page_content(row: pd.Series) -> str:
    price_str    = f"${row['price']:.2f}" if row["price"] > 0 else "Price not available"
    verified_str = "Verified Purchase" if row["verified_purchase"] == "True" else "Unverified Purchase"
    return (
        f"Product: {row['product_title']}\n"
        f"Category: {row['main_category']}\n"
        f"Price: {price_str}\n"
        f"Product Avg Rating: {row['average_rating']}/5\n"
        f"Review Rating: {int(float(row['rating']))}/5\n"
        f"Purchase Type: {verified_str}\n"
        f"Review Title: {row['review_title']}\n"
        f"Review: {row['review_text']}"
    )


# ── ChromaDB ──────────────────────────────────────────────────────────────────

def get_chroma_collection() -> chromadb.Collection:
    Path(settings.CHROMA_STORE_PATH).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=settings.CHROMA_STORE_PATH,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def ingest(sample: int = None) -> None:
    device = "GPU" if _ON_GPU else "CPU"
    print(f"Device       : {device}")
    print(f"CSV chunk    : {CSV_CHUNK_SIZE:,} rows")
    print(f"Embed batch  : {EMBED_BATCH} docs/batch")
    print()

    collection     = get_chroma_collection()
    already_stored = collection.count()
    embedder       = get_embedder()

    print(f"Already in ChromaDB: {already_stored:,} documents")

    # Count total CSV rows for progress bar (fast pass)
    total_rows = sum(1 for _ in open(settings.CSV_PATH, encoding="utf-8")) - 1
    limit      = min(sample, total_rows) if sample else total_rows

    if already_stored >= limit:
        print(f"Already complete ({already_stored:,}/{limit:,}). Nothing to do.")
        return

    print(f"Ingesting rows {already_stored:,} → {limit:,} ...\n")

    pbar        = tqdm(total=limit - already_stored, desc="Ingesting", unit="docs")
    global_idx  = 0
    total_added = 0

    for chunk_df in pd.read_csv(
        settings.CSV_PATH,
        usecols=REQUIRED_COLS,
        dtype=str,
        chunksize=CSV_CHUNK_SIZE,
        low_memory=False,
    ):
        chunk_df   = _clean_chunk(chunk_df)
        chunk_size = len(chunk_df)

        # Skip chunks entirely below the resume point
        if global_idx + chunk_size <= already_stored:
            global_idx += chunk_size
            continue

        # Trim rows at start of partial chunk already stored
        skip     = max(0, already_stored - global_idx)
        chunk_df = chunk_df.iloc[skip:].reset_index(drop=True)

        # Honour --sample cap
        remaining = (sample - already_stored - total_added) if sample else len(chunk_df)
        chunk_df  = chunk_df.iloc[:remaining].reset_index(drop=True)

        if chunk_df.empty:
            global_idx += chunk_size
            continue

        # Build texts + metadata for this chunk
        texts     = [_build_page_content(row) for _, row in chunk_df.iterrows()]
        metadatas = [
            {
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
            for _, row in chunk_df.iterrows()
        ]

        # Embed in EMBED_BATCH sub-batches and store immediately
        n_sub = math.ceil(len(texts) / EMBED_BATCH)
        for b in range(n_sub):
            t_batch  = texts    [b * EMBED_BATCH : (b + 1) * EMBED_BATCH]
            m_batch  = metadatas[b * EMBED_BATCH : (b + 1) * EMBED_BATCH]
            start_id = already_stored + total_added + b * EMBED_BATCH
            ids      = [str(start_id + j) for j in range(len(t_batch))]

            try:
                embeddings = embedder.embed_documents(t_batch)
                collection.add(
                    ids=ids,
                    documents=t_batch,
                    embeddings=embeddings,
                    metadatas=m_batch,
                )
            except Exception as e:
                print(f"\n  [Warning] Skipping batch (error: {e})")
                continue

        total_added += len(texts)
        pbar.update(len(texts))
        global_idx  += chunk_size

        if sample and total_added >= (sample - already_stored):
            break

    pbar.close()
    print(f"\nDone.")
    print(f"  Added this run   : {total_added:,}")
    print(f"  Total in ChromaDB: {collection.count():,}")
    print(f"  Stored at        : {settings.CHROMA_STORE_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample", type=int, default=None,
        help="Ingest only N documents (testing). Omit for full 1M dataset."
    )
    args = parser.parse_args()
    ingest(sample=args.sample)
