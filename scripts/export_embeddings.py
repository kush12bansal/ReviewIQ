import chromadb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from chromadb.config import Settings as ChromaSettings
from tqdm import tqdm

CHROMA_PATH    = "/teamspace/studios/this_studio/data/chroma_store"
COLLECTION     = "reviews"
OUTPUT_FILE    = "/teamspace/studios/this_studio/embeddings.parquet"
BATCH_SIZE     = 2000   # smaller batch — write immediately, never accumulate


def export():
    client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    collection = client.get_collection(name=COLLECTION)
    total = collection.count()
    print(f"Total documents: {total:,}")
    print(f"Exporting in batches of {BATCH_SIZE:,} (writing each batch to disk)...")

    writer = None  # parquet writer opened on first batch

    for offset in tqdm(range(0, total, BATCH_SIZE), desc="Exporting", unit="batch"):
        results = collection.get(
            include=["embeddings", "documents", "metadatas"],
            limit=BATCH_SIZE,
            offset=offset,
        )

        # Build a small batch DataFrame and write immediately — never accumulate
        batch_df = pd.DataFrame({
            "id":        results["ids"],
            "document":  results["documents"],
            "embedding": [list(e) for e in results["embeddings"]],
            "metadata":  results["metadatas"],
        })

        table = pa.Table.from_pandas(batch_df, preserve_index=False)

        if writer is None:
            writer = pq.ParquetWriter(OUTPUT_FILE, table.schema)
        writer.write_table(table)

    if writer:
        writer.close()

    import os
    size_gb = os.path.getsize(OUTPUT_FILE) / 1024**3
    print(f"\nDone. File: {OUTPUT_FILE} ({size_gb:.2f} GB)")


if __name__ == "__main__":
    export()
