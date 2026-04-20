from pathlib import Path
import os
import psycopg2
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent.parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)


def create_tables() -> None:
    db_name = os.getenv("DB_NAME")
    db_user = os.getenv("DB_USER")
    db_password = os.getenv("DB_PASSWORD")
    db_host = os.getenv("DB_HOST", "localhost")
    db_port = os.getenv("DB_PORT", "5432")

    if not all([db_name, db_user, db_password]):
        raise ValueError("Database credentials missing in .env")

    conn = psycopg2.connect(
        dbname=db_name,
        user=db_user,
        password=db_password,
        host=db_host,
        port=db_port
    )
    cur = conn.cursor()

    create_products_table = """
    CREATE TABLE IF NOT EXISTS products (
        parent_asin TEXT PRIMARY KEY,
        category TEXT,
        main_category TEXT,
        product_title TEXT,
        average_rating NUMERIC,
        rating_number INTEGER,
        price NUMERIC
    );
    """

    create_reviews_table = """
    CREATE TABLE IF NOT EXISTS reviews (
        review_id BIGSERIAL PRIMARY KEY,
        parent_asin TEXT NOT NULL,
        asin TEXT,
        user_id TEXT,
        category TEXT,
        review_title TEXT,
        review_text TEXT NOT NULL,
        rating NUMERIC NOT NULL,
        helpful_vote INTEGER DEFAULT 0,
        verified_purchase BOOLEAN DEFAULT FALSE,
        review_timestamp TIMESTAMP,
        CONSTRAINT fk_parent_asin
            FOREIGN KEY (parent_asin)
            REFERENCES products(parent_asin)
            ON DELETE CASCADE
    );
    """

    index_queries = [
        "CREATE INDEX IF NOT EXISTS idx_reviews_parent_asin ON reviews(parent_asin);",
        "CREATE INDEX IF NOT EXISTS idx_reviews_category ON reviews(category);",
        "CREATE INDEX IF NOT EXISTS idx_reviews_rating ON reviews(rating);",
        "CREATE INDEX IF NOT EXISTS idx_reviews_timestamp ON reviews(review_timestamp);",
        "CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);",
        "CREATE INDEX IF NOT EXISTS idx_products_main_category ON products(main_category);"
    ]

    print("Creating products table...")
    cur.execute(create_products_table)

    print("Creating reviews table...")
    cur.execute(create_reviews_table)

    print("Creating indexes...")
    for query in index_queries:
        cur.execute(query)

    conn.commit()
    cur.close()
    conn.close()

    print("✓ Tables and indexes created successfully.")


if __name__ == "__main__":
    create_tables()