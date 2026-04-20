"""
init_db.py — Load structured data from merged_data1.csv into SQLite.

Creates two tables:
  - products : one row per unique product (deduplicated by parent_asin)
  - reviews  : one row per review

Run once before starting the SQL agent:
    python -m db.init_db
"""

import sqlite3
import pandas as pd
from pathlib import Path
from config.settings import settings


# ── Column selections from merged_data1.csv ──────────────────────────────────

PRODUCT_COLS = [
    "parent_asin",
    "product_title",
    "main_category",
    "category",
    "price",
    "average_rating",
    "rating_number",
]

REVIEW_COLS = [
    "parent_asin",
    "asin",
    "user_id",
    "review_title",
    "review_text",
    "rating",
    "helpful_vote",
    "verified_purchase",
    "review_timestamp",
]


# ── Table definitions ─────────────────────────────────────────────────────────

CREATE_PRODUCTS = """
CREATE TABLE IF NOT EXISTS products (
    parent_asin     TEXT PRIMARY KEY,
    product_title   TEXT,
    main_category   TEXT,
    category        TEXT,
    price           REAL,
    average_rating  REAL,
    rating_number   REAL
);
"""

CREATE_REVIEWS = """
CREATE TABLE IF NOT EXISTS reviews (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    parent_asin       TEXT,
    asin              TEXT,
    user_id           TEXT,
    review_title      TEXT,
    review_text       TEXT,
    rating            REAL,
    helpful_vote      INTEGER,
    verified_purchase TEXT,
    review_timestamp  TEXT,
    FOREIGN KEY (parent_asin) REFERENCES products (parent_asin)
);
"""

CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_reviews_parent_asin ON reviews (parent_asin);",
    "CREATE INDEX IF NOT EXISTS idx_reviews_rating ON reviews (rating);",
    "CREATE INDEX IF NOT EXISTS idx_reviews_verified ON reviews (verified_purchase);",
    "CREATE INDEX IF NOT EXISTS idx_reviews_timestamp ON reviews (review_timestamp);",
    "CREATE INDEX IF NOT EXISTS idx_products_category ON products (main_category);",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_csv() -> pd.DataFrame:
    print(f"Loading CSV from: {settings.CSV_PATH}")
    df = pd.read_csv(
        settings.CSV_PATH,
        usecols=PRODUCT_COLS + [c for c in REVIEW_COLS if c not in PRODUCT_COLS],
        dtype=str,          # load everything as string first — avoids type errors
        low_memory=False,
    )
    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    print("Cleaning data...")

    # Drop rows with no review text or product ID — useless for both agents
    df = df.dropna(subset=["review_text", "parent_asin"])
    df = df[df["review_text"].str.strip() != ""]

    # Fill optional nulls
    df["review_title"]  = df["review_title"].fillna("").str.strip()
    df["product_title"] = df["product_title"].fillna("Unknown Product").str.strip()
    df["price"]         = pd.to_numeric(df["price"], errors="coerce")   # null if not a number
    df["average_rating"]= pd.to_numeric(df["average_rating"], errors="coerce")
    df["rating_number"] = pd.to_numeric(df["rating_number"], errors="coerce")
    df["rating"]        = pd.to_numeric(df["rating"], errors="coerce").clip(1, 5)
    df["helpful_vote"]  = pd.to_numeric(df["helpful_vote"], errors="coerce").fillna(0).astype(int)

    # Normalize verified_purchase to string 'True'/'False'
    df["verified_purchase"] = df["verified_purchase"].astype(str).str.strip().str.capitalize()
    df["verified_purchase"] = df["verified_purchase"].where(
        df["verified_purchase"].isin(["True", "False"]), "False"
    )

    # Remove exact duplicate reviews on the same product
    df = df.drop_duplicates(subset=["parent_asin", "review_text"])
    df = df.reset_index(drop=True)

    print(f"  Clean rows: {len(df):,}")
    return df


def _already_loaded(conn: sqlite3.Connection) -> bool:
    """Return True if both tables exist and have data — skip re-loading."""
    try:
        cur = conn.execute("SELECT COUNT(*) FROM products")
        p_count = cur.fetchone()[0]
        cur = conn.execute("SELECT COUNT(*) FROM reviews")
        r_count = cur.fetchone()[0]
        if p_count > 0 and r_count > 0:
            print(f"  Database already loaded: {p_count:,} products, {r_count:,} reviews. Skipping.")
            return True
    except sqlite3.OperationalError:
        pass    # tables don't exist yet
    return False


def _insert_products(conn: sqlite3.Connection, df: pd.DataFrame) -> None:
    print("Inserting products...")
    products_df = (
        df[PRODUCT_COLS]
        .drop_duplicates(subset=["parent_asin"])
        .dropna(subset=["parent_asin"])
        .reset_index(drop=True)
    )
    products_df.to_sql(
        "products",
        conn,
        if_exists="append",
        index=False,
        chunksize=5_000,
    )
    print(f"  Inserted {len(products_df):,} products")


def _insert_reviews(conn: sqlite3.Connection, df: pd.DataFrame) -> None:
    print("Inserting reviews...")
    reviews_df = df[REVIEW_COLS].reset_index(drop=True)
    reviews_df.to_sql(
        "reviews",
        conn,
        if_exists="append",
        index=False,
        chunksize=10_000,
    )
    print(f"  Inserted {len(reviews_df):,} reviews")


# ── Main entry point ──────────────────────────────────────────────────────────

def init_db() -> None:
    db_path = Path(settings.SQLITE_DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)

    try:
        # Create tables
        conn.execute(CREATE_PRODUCTS)
        conn.execute(CREATE_REVIEWS)
        for idx_sql in CREATE_INDEXES:
            conn.execute(idx_sql)
        conn.commit()

        # Skip if already populated
        if _already_loaded(conn):
            return

        # Load, clean, insert
        df = _load_csv()
        df = _clean(df)

        _insert_products(conn, df)
        _insert_reviews(conn, df)
        conn.commit()

        # Final counts
        p = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        r = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
        print(f"\nDone. SQLite database ready at: {db_path}")
        print(f"  products : {p:,} rows")
        print(f"  reviews  : {r:,} rows")

    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
