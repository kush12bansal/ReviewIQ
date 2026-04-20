from pathlib import Path
import os
import psycopg2
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent.parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)


def sanity_check_db() -> None:
    db_name = os.getenv("DB_NAME", "").strip()
    db_user = os.getenv("DB_USER", "").strip()
    db_password = os.getenv("DB_PASSWORD", "").strip()
    db_host = os.getenv("DB_HOST", "localhost").strip()
    db_port = os.getenv("DB_PORT", "5432").strip()

    if not all([db_name, db_user, db_password, db_host, db_port]):
        raise ValueError("Database credentials missing or malformed in .env")

    conn = psycopg2.connect(
        dbname=db_name,
        user=db_user,
        password=db_password,
        host=db_host,
        port=db_port
    )
    cur = conn.cursor()

    queries = {
        "Total products": """
            SELECT COUNT(*) FROM products;
        """,
        "Total reviews": """
            SELECT COUNT(*) FROM reviews;
        """,
        "Unique products in reviews": """
            SELECT COUNT(DISTINCT parent_asin) FROM reviews;
        """,
        "Join count (reviews successfully linked to products)": """
            SELECT COUNT(*)
            FROM reviews r
            JOIN products p
            ON r.parent_asin = p.parent_asin;
        """,
        "Average review rating": """
            SELECT ROUND(AVG(rating)::numeric, 2) FROM reviews;
        """,
        "Average product rating": """
            SELECT ROUND(AVG(average_rating)::numeric, 2) FROM products;
        """,
        "Top 10 categories by review count": """
            SELECT category, COUNT(*) AS review_count
            FROM reviews
            GROUP BY category
            ORDER BY review_count DESC
            LIMIT 10;
        """,
        "Top 10 categories by product count": """
            SELECT category, COUNT(*) AS product_count
            FROM products
            GROUP BY category
            ORDER BY product_count DESC
            LIMIT 10;
        """,
        "Recent reviews sample": """
            SELECT review_id, parent_asin, rating, review_timestamp
            FROM reviews
            ORDER BY review_timestamp DESC
            LIMIT 5;
        """,
        "Products with missing price": """
            SELECT COUNT(*) FROM products
            WHERE price IS NULL;
        """,
        "Reviews with null timestamp": """
            SELECT COUNT(*) FROM reviews
            WHERE review_timestamp IS NULL;
        """,
        "Reviews with missing product match (should be 0)": """
            SELECT COUNT(*)
            FROM reviews r
            LEFT JOIN products p
            ON r.parent_asin = p.parent_asin
            WHERE p.parent_asin IS NULL;
        """
    }

    try:
        for label, query in queries.items():
            print(f"\n=== {label} ===")
            cur.execute(query)
            rows = cur.fetchall()
            for row in rows:
                print(row)

    except Exception as e:
        print(f"Error while running sanity checks: {e}")
    finally:
        cur.close()
        conn.close()
        print("\n✓ Sanity check complete.")


if __name__ == "__main__":
    sanity_check_db()