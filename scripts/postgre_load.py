from pathlib import Path
import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent.parent
ENV_PATH = BASE_DIR / ".env"

PROCESSED_DIR = BASE_DIR / "data" / "processed"
REVIEWS_PATH = PROCESSED_DIR / "clean_reviews1.csv"
META_PATH = PROCESSED_DIR / "clean_metadata1.csv"

load_dotenv(ENV_PATH)


def load_to_postgres() -> None:
    db_name = os.getenv("DB_NAME", "").strip()
    db_user = os.getenv("DB_USER", "").strip()
    db_password = os.getenv("DB_PASSWORD_POST", "").strip()
    db_host = os.getenv("DB_HOST", "localhost").strip()
    db_port = os.getenv("DB_PORT", "5432").strip()

    if not all([db_name, db_user, db_password, db_host, db_port]):
        raise ValueError("Database credentials missing or malformed in .env")

    if not REVIEWS_PATH.exists():
        raise FileNotFoundError(f"Reviews file not found: {REVIEWS_PATH}")

    if not META_PATH.exists():
        raise FileNotFoundError(f"Metadata file not found: {META_PATH}")

    database_url = f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"
    engine = create_engine(database_url)

    print("Reading cleaned metadata...")
    meta_df = pd.read_csv(META_PATH)

    print("Reading cleaned reviews...")
    reviews_df = pd.read_csv(REVIEWS_PATH)

    # --- Clean / normalize metadata types ---
    meta_df["parent_asin"] = meta_df["parent_asin"].astype(str).str.strip()
    meta_df["average_rating"] = pd.to_numeric(meta_df["average_rating"], errors="coerce")
    meta_df["rating_number"] = pd.to_numeric(meta_df["rating_number"], errors="coerce").astype("Int64")
    meta_df["price"] = pd.to_numeric(meta_df["price"], errors="coerce")

    meta_df = meta_df[meta_df["parent_asin"].notna()]
    meta_df = meta_df[meta_df["parent_asin"] != ""]
    meta_df = meta_df.drop_duplicates(subset=["parent_asin"], keep="first")

    # --- Clean / normalize reviews types ---
    reviews_df["parent_asin"] = reviews_df["parent_asin"].astype(str).str.strip()
    reviews_df["rating"] = pd.to_numeric(reviews_df["rating"], errors="coerce")
    reviews_df["helpful_vote"] = pd.to_numeric(reviews_df["helpful_vote"], errors="coerce").fillna(0).astype(int)
    reviews_df["review_timestamp"] = pd.to_datetime(reviews_df["review_timestamp"], errors="coerce")

    reviews_df = reviews_df[reviews_df["parent_asin"].notna()]
    reviews_df = reviews_df[reviews_df["parent_asin"] != ""]

    # --- IMPORTANT FIX: keep only reviews whose product exists in metadata ---
    valid_parent_asins = set(meta_df["parent_asin"].unique())
    original_review_count = len(reviews_df)

    reviews_df = reviews_df[reviews_df["parent_asin"].isin(valid_parent_asins)].copy()

    dropped_reviews = original_review_count - len(reviews_df)

    print(f"Metadata rows to load: {len(meta_df):,}")
    print(f"Review rows before FK filtering: {original_review_count:,}")
    print(f"Review rows after FK filtering: {len(reviews_df):,}")
    print(f"Dropped reviews without matching product: {dropped_reviews:,}")

    # Optional check: should be zero now
    missing_keys = set(reviews_df["parent_asin"].unique()) - valid_parent_asins
    print(f"Remaining unmatched parent_asin count: {len(missing_keys)}")

    with engine.begin() as conn:
        print("Clearing old table data...")
        conn.exec_driver_sql("TRUNCATE TABLE reviews RESTART IDENTITY CASCADE;")
        conn.exec_driver_sql("TRUNCATE TABLE products CASCADE;")

    print("Loading products table...")
    meta_df.to_sql(
        "products",
        con=engine,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=5000,
    )
    print("✓ Products loaded.")

    print("Loading reviews table...")
    reviews_df.to_sql(
        "reviews",
        con=engine,
        if_exists="append",
        index=False,
        chunksize=1000,
    )
    print("✓ Reviews loaded.")

    print("✓ Data loaded successfully into PostgreSQL.")


if __name__ == "__main__":
    load_to_postgres()