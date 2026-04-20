"""
test_agent_graph.py — Test the ReviewIQ multi-agent LangGraph system.

Tests all 3 routing scenarios:
  - RAG only  (opinions)
  - SQL only  (statistics)
  - Hybrid    (both tools)

Run:
    python -m scripts.test_agent_graph
"""

import time
from agents.graph import ask


QUERIES = [
    # RAG only — agent should call search_reviews
    ("RAG",    "What do customers say about noise cancelling headphones?"),

    # SQL only — agent should call query_database
    ("SQL",    "How many verified reviews are there in the Electronics category?"),

    # Hybrid — agent should call both tools
    ("HYBRID", "What is the average rating of Bluetooth speakers and are they worth buying?"),

    # Hybrid complex — SQL first to find category, then RAG for opinions
    ("HYBRID", "Which product category has the most complaints and what do customers say about them?"),
]


def main():
    for query_type, question in QUERIES:
        print(f"\n{'='*65}")
        print(f"[{query_type}] {question}")
        print('='*65)

        start = time.time()
        try:
            result = ask(question)
            print(f"\nAnswer:\n{result['answer']}")
            print(f"\nTools used : {result['tools_used']}")
            print(f"Steps      : {result['steps']}")
        except Exception as e:
            print(f"Error: {e}")

        print(f"Time: {time.time() - start:.1f}s")
        if question != QUERIES[-1][1]:
            print("\n[Waiting 30s between queries to avoid rate limits...]")
            time.sleep(30)


if __name__ == "__main__":
    main()
