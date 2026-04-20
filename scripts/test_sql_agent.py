import time
from agents.sql_agent import ask_sql_agent


def main():
    questions = [
        # Basic counts
        "What is the total number of reviews in the database?",
        "How many unique products are there?",
        "find the product with the highest number of ratings of each category. Show category, product title, and rating_number.",
        
        # # Rating analysis
        "What is the average rating across all reviews?",
        "How many reviews have a 5-star rating?",
        "What percentage of reviews are from verified purchases?",
        
        # # Category insights
        "Which 5 main categories have the most reviews?",
        "What is the average rating for each main category? Show top 5.",
        
        # # Product insights
        "Which product has the most reviews? Show the product title and review count.",
        "What are the top 5 highest-rated products with at least 100 reviews?",
        "Show 5 products with the lowest average rating that have more than 50 reviews.",
        
        # # Helpful votes
        "Which 5 reviews have the most helpful votes? Show review title and vote count.",
        
        # # Time-based
        "How many reviews were posted in 2023?",
        
        # # Price analysis
        "What is the average price of products in the Electronics category?",
    ]

    for i, q in enumerate(questions, start=1):
        print(f"\n{'='*50}")
        print(f"Query {i}: {q}")
        print('='*50)
        start = time.time()
        try:
            answer = ask_sql_agent(q)
            print(f"Answer: {answer}")
        except Exception as e:
            print(f"Error: {e}")
        elapsed = time.time() - start
        gap = max(0, 10 - elapsed)  # skip sleep if backoff already waited long enough
        if gap:
            time.sleep(gap)


if __name__ == "__main__":
    main()