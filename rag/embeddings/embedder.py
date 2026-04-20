"""
embedder.py — BGE-large embedding model wrapper.

Uses BAAI/bge-large-en-v1.5 (local, free, 1024-dim).
Loaded once as a singleton and reused across ingestion and retrieval.

First run downloads ~1.3GB model from HuggingFace to ~/.cache/huggingface/
Subsequent runs load from cache instantly.
"""

import torch
from langchain_huggingface import HuggingFaceEmbeddings

MODEL_NAME = "BAAI/bge-large-en-v1.5"

_embedder = None


def get_embedder() -> HuggingFaceEmbeddings:
    """
    Return the singleton embedding model.
    Auto-detects GPU if available, falls back to CPU.
    """
    global _embedder
    if _embedder is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading embedding model '{MODEL_NAME}' on {device}...")

        _embedder = HuggingFaceEmbeddings(
            model_name=MODEL_NAME,
            model_kwargs={"device": device},
            encode_kwargs={
                "normalize_embeddings": True,   # cosine similarity works best normalized
                "batch_size": 128 if device == "cuda" else 32,
            },
        )
        print("  Embedding model ready.")
    return _embedder
