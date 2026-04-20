import argparse
import math
import shutil
import sqlite3
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from tqdm import tqdm

from config.settings import settings
from rag.embeddings.embedder import get_embedder

BATCH_SIZE       = 64       # smaller batch for CPU stability
OLD_SQLITE_PATH  = Path(settings.CHROMA_STORE_PATH) / "chroma.sqlite3"
NEW_STORE_PATH   = Path(settings.CHROMA_STORE_PATH + "_new")
COLLECTION_NAME  = "reviews"


def read_from_old_store() -> tuple[list[str], list[dict], list[str]]:
    """
    Extract documents, metadata, and IDs from the existing chroma.sqlite3.
    All three are stored safely in sqlite3 even when the HNSW index is broken.
    """
    conn = sqlite3.connect(str(OLD_SQLITE_PATH))

    # Get all document texts (stored in fulltext search content table)
    print("Reading documents from chroma.sqlite3...")
    rows = conn.execute(
        "SELECT id, c0 FROM embedding_fulltext_search_content ORDER BY id"
    ).fetchall()

    # Get all metadata per embedding_id
    print("Reading metadata...")
    meta_rows = conn.execute("""
        SELECT em.id, em.key, em.string_value, em.int_value, em.float_value, em.bool_value
        FROM embedding_metadata em
        ORDER BY em.id
    """).fetchall()

    # Get embedding_id strings (the original IDs like "0", "1", "2"...)
    print("Reading embedding IDs...")
    id_rows = conn.execute(
        "SELECT id, embedding_id FROM embeddings ORDER BY id"
    ).fetchall()

    conn.close()

    # Build metadata dict per row id
    meta_by_id = {}
    for row_id, key, sv, iv, fv, bv in meta_rows:
        if row_id not in meta_by_id:
            meta_by_id[row_id] = {}
        if sv is not None:
            meta_by_id[row_id][key] = sv
        elif fv is not None:
            meta_by_id[row_id][key] = float(fv)
        elif iv is not None:
            meta_by_id[row_id][key] = int(iv)
        elif bv is not None:
            meta_by_id[row_id][key] = bool(bv)

    # Map row_id → embedding_id string
    id_map = {row_id: emb_id for row_id, emb_id in id_rows}

    # ChromaDB internal keys — must be stripped before re-inserting
    RESERVED_KEYS = {"chroma:document", "chroma:embedding"}

    # Assemble final lists
    texts     = []
    metadatas = []
    ids       = []

    for row_id, text in rows:
        texts.append(text)
        raw_meta = meta_by_id.get(row_id, {})
        # Remove any reserved ChromaDB keys from metadata
        clean_meta = {k: v for k, v in raw_meta.items() if k not in RESERVED_KEYS}
        metadatas.append(clean_meta)
        ids.append(id_map.get(row_id, str(row_id)))

    print(f"  Loaded {len(texts):,} documents")
    return texts, metadatas, ids


def rebuild(sample: int = None) -> None:
    print("=== ChromaDB Recovery ===")
    print(f"Source  : {OLD_SQLITE_PATH}")
    print(f"New store: {NEW_STORE_PATH}")
    print()

    texts, metadatas, ids = read_from_old_store()

    # Apply sample cap if specified
    if sample and sample < len(texts):
        texts     = texts    [:sample]
        metadatas = metadatas[:sample]
        ids       = ids      [:sample]
        print(f"Sample cap: using first {sample:,} of {len(texts):,} documents\n")

    # Connect to NEW store (separate folder so old data is untouched)
    NEW_STORE_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(NEW_STORE_PATH),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    already_done = collection.count()
    if already_done >= len(texts):
        print(f"Already complete ({already_done:,} docs). Swapping stores...")
        _swap_stores()
        return

    # Resume from where we left off
    texts     = texts    [already_done:]
    metadatas = metadatas[already_done:]
    ids       = ids      [already_done:]
    print(f"Resuming from {already_done:,}. {len(texts):,} remaining.\n")

    embedder      = get_embedder()
    total_batches = math.ceil(len(texts) / BATCH_SIZE)

    for i in tqdm(range(total_batches), desc="Rebuilding", unit="batch"):
        t_batch = texts    [i * BATCH_SIZE : (i + 1) * BATCH_SIZE]
        m_batch = metadatas[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]
        i_batch = ids      [i * BATCH_SIZE : (i + 1) * BATCH_SIZE]

        try:
            embeddings = embedder.embed_documents(t_batch)
            collection.add(
                ids=i_batch,
                documents=t_batch,
                embeddings=embeddings,
                metadatas=m_batch,
            )
        except Exception as e:
            print(f"\n  [Warning] Batch {i} failed: {e}. Skipping...")
            continue

    final = collection.count()
    print(f"\nRebuild complete: {final:,} documents in new store.")
    _swap_stores()


def _swap_stores() -> None:
    """Replace the broken chroma_store with the freshly rebuilt one."""
    old_path    = Path(settings.CHROMA_STORE_PATH)
    backup_path = Path(str(old_path) + "_backup")

    print(f"\nSwapping stores...")
    if backup_path.exists():
        shutil.rmtree(backup_path)
    old_path.rename(backup_path)
    NEW_STORE_PATH.rename(old_path)
    print(f"Done. Old store backed up to: {backup_path}")
    print(f"New store active at: {old_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None,
        help="Rebuild only first N documents (e.g. 50000 for overnight CPU run)")
    args = parser.parse_args()
    rebuild(sample=args.sample)
