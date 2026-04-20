import shutil
from pathlib import Path

import chromadb
import pyarrow.parquet as pq
from chromadb.config import Settings as ChromaSettings
from tqdm import tqdm

from config.settings import settings

PARQUET_FILE    = "data/embeddings.parquet"
COLLECTION_NAME = "reviews"
NEW_STORE_PATH  = Path(settings.CHROMA_STORE_PATH + "_new")
BATCH_SIZE      = 1000


def import_embeddings():
    print("=== ChromaDB Re-indexing from Parquet ===")
    print(f"Source : {PARQUET_FILE}")
    print(f"Target : {NEW_STORE_PATH}")
    print()

    pf    = pq.ParquetFile(PARQUET_FILE)
    total = pf.metadata.num_rows
    print(f"Parquet rows: {total:,}\n")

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
    if already_done >= total:
        print(f"Already complete ({already_done:,} docs). Swapping stores...")
        _swap_stores()
        return

    print(f"Resuming from {already_done:,}. {total - already_done:,} remaining.\n")

    inserted   = 0
    batch_iter = pf.iter_batches(batch_size=BATCH_SIZE)

    # Skip already-done batches
    skip_rows = already_done
    with tqdm(total=total - already_done, desc="Re-indexing", unit="docs") as pbar:
        for record_batch in batch_iter:
            df = record_batch.to_pandas()

            # Skip rows already inserted on resume
            if skip_rows > 0:
                skip = min(skip_rows, len(df))
                df = df.iloc[skip:].reset_index(drop=True)
                skip_rows -= skip
                if df.empty:
                    continue

            try:
                collection.add(
                    ids=df["id"].tolist(),
                    embeddings=df["embedding"].tolist(),
                    documents=df["document"].tolist(),
                    metadatas=df["metadata"].tolist(),
                )
                inserted += len(df)
                pbar.update(len(df))
            except Exception as e:
                print(f"\n  [Warning] Batch failed: {e}. Skipping...")
                continue

    final = collection.count()
    print(f"\nRe-indexing complete: {final:,} documents.")
    _swap_stores()


def _swap_stores():
    old_path    = Path(settings.CHROMA_STORE_PATH)
    backup_path = Path(str(old_path) + "_backup")
    print(f"\nSwapping stores...")
    if backup_path.exists():
        shutil.rmtree(backup_path)
    old_path.rename(backup_path)
    NEW_STORE_PATH.rename(old_path)
    print(f"Done. Backup at: {backup_path}")
    print(f"New store active at: {old_path}")


if __name__ == "__main__":
    import_embeddings()
