"""
test_rag_agent.py — End-to-end test of the RAG pipeline.

NOTE: Run ingestion first with full or sample data:
    python -m rag.ingestion.ingest --sample 5000

Then run this test:
    python -m scripts.test_rag_agent
"""

import time
from rag.rag_agent import ask_rag_agent


def main():
    questions = [
        # Opinion / sentiment queries
        "What do customers say about battery life in electronics?",
        "Why do users dislike beauty products?",
        "What are common complaints about Bluetooth speakers?",

        # Buy decision queries
        "Should I buy a cheap phone charger?",
        "Is it worth buying a fidget toy for adults?",

        # Category-specific queries
        "What do verified buyers say about sports equipment?",
        "What are the pros and cons of home audio products?",

        # Price-filtered queries
        "What do people say about products under $25?",

        # Positive / negative filtered
        "What are the best things about highly rated beauty products?",
        "What are the biggest problems with low-rated electronics?",
    ]

    for i, q in enumerate(questions, start=1):
        print(f"\n{'='*60}")
        print(f"Query {i}: {q}")
        print('='*60)

        start = time.time()
        try:
            answer = ask_rag_agent(q)
            print(f"\n{answer}")
        except Exception as e:
            print(f"Error: {e}")

        elapsed = time.time() - start
        print(f"\n[{elapsed:.1f}s]")

        # Respect NVIDIA rate limits between queries
        gap = max(0, 10 - elapsed)
        if gap and i < len(questions):
            time.sleep(gap)


if __name__ == "__main__":
    main()
