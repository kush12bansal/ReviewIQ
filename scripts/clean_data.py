from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).parent.parent

REVIEWS_PATH = BASE_DIR / "data" / "raw" / "data_raw_data_combined_all_reviews.csv"
META_PATH = BASE_DIR / "data" / "raw" / "data_raw_data_combined_all_meta.csv"

PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_REVIEWS_PATH = PROCESSED_DIR / "clean_reviews1.csv"
CLEAN_META_PATH = PROCESSED_DIR / "clean_metadata1.csv"
MERGED_PATH = PROCESSED_DIR / "merged_data1.csv"
FINAL_MERGED_PATH = PROCESSED_DIR / "final_merged1.csv"


# CLEAN REVIEWS
def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    print("\nCleaning reviews...")

    required_cols = [
        "rating",
        "title",
        "text",
        "asin",
        "parent_asin",
        "user_id",
        "timestamp",
        "helpful_vote",
        "verified_purchase",
        "category",
        "review_timestamp",
    ]

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing review columns: {missing}")

    df = df[required_cols].copy()

    # Remove invalid rows
    df = df[df["text"].notna()]
    df = df[df["parent_asin"].notna()]

    # Clean strings
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["asin"] = df["asin"].fillna("").astype(str).str.strip()
    df["parent_asin"] = df["parent_asin"].astype(str).str.strip()
    df["user_id"] = df["user_id"].fillna("").astype(str).str.strip()
    df["category"] = df["category"].fillna("Unknown").astype(str).str.strip()

    # Remove empty / very short reviews
    df = df[df["text"] != ""]
    df = df[df["text"].str.len() >= 20]
    df = df[df["parent_asin"] != ""]

    # Convert types
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["helpful_vote"] = pd.to_numeric(df["helpful_vote"], errors="coerce").fillna(0).astype(int)

    # Safe boolean normalization
    df["verified_purchase"] = (
        df["verified_purchase"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )
    df["verified_purchase"] = df["verified_purchase"].fillna(False)

    # Use review_timestamp directly since it already exists
    df["review_timestamp"] = pd.to_datetime(df["review_timestamp"], errors="coerce")
    df = df[df["review_timestamp"].notna()]

    # Keep valid ratings
    df = df[df["rating"].between(1, 5)]

    # Remove duplicates
    df = df.drop_duplicates(
        subset=["parent_asin", "user_id", "review_timestamp", "text"],
        keep="first"
    )

    # Rename columns
    df = df.rename(columns={
        "title": "review_title",
        "text": "review_text",
    })

    # Final order
    df = df[
        [
            "parent_asin",
            "asin",
            "user_id",
            "category",
            "review_title",
            "review_text",
            "rating",
            "helpful_vote",
            "verified_purchase",
            "review_timestamp",
        ]
    ].copy()

    print(f"Cleaned reviews shape: {df.shape}")
    return df



# CLEAN METADATA
def clean_metadata(df: pd.DataFrame) -> pd.DataFrame:
    print("\nCleaning metadata...")

    required_cols = [
        "parent_asin",
        "main_category",
        "title",
        "average_rating",
        "rating_number",
        "price",
        "category",
    ]

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing metadata columns: {missing}")

    df = df[required_cols].copy()

    # Clean strings
    df["parent_asin"] = df["parent_asin"].fillna("").astype(str).str.strip()
    df["main_category"] = df["main_category"].fillna("Unknown").astype(str).str.strip()
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["category"] = df["category"].fillna("Unknown").astype(str).str.strip()

    # Numeric conversion
    df["average_rating"] = pd.to_numeric(df["average_rating"], errors="coerce")
    df["rating_number"] = pd.to_numeric(df["rating_number"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # Remove invalid rows
    df = df[df["parent_asin"] != ""]

    # Remove duplicates by product id
    df = df.drop_duplicates(subset=["parent_asin"], keep="first")

    # Rename
    df = df.rename(columns={
        "title": "product_title",
    })

    # Final order
    df = df[
        [
            "parent_asin",
            "category",
            "main_category",
            "product_title",
            "average_rating",
            "rating_number",
            "price",
        ]
    ].copy()

    print(f"Cleaned metadata shape: {df.shape}")
    return df


# MERGE
def merge_data(reviews_df: pd.DataFrame, meta_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\nMerging reviews with metadata...")

    merged_df = reviews_df.merge(
        meta_df,
        on="parent_asin",
        how="left",
        suffixes=("", "_meta")
    )

    # Keep only rows with successful metadata mapping
    final_merged_df = merged_df[merged_df["product_title"].notna()].copy()

    print(f"Merged shape: {merged_df.shape}")
    print(f"Final usable merged shape: {final_merged_df.shape}")

    return merged_df, final_merged_df



# MAIN EXECUTION
def clean_data(sample_size: int | None = None) -> None:
    print("Loading datasets...")

    if not REVIEWS_PATH.exists():
        
        raise FileNotFoundError(f"Reviews file not found: {REVIEWS_PATH}")
    if not META_PATH.exists():
        raise FileNotFoundError(f"Metadata file not found: {META_PATH}")

    if sample_size is not None:
        reviews_df = pd.read_csv(REVIEWS_PATH, nrows=sample_size)
        meta_df = pd.read_csv(META_PATH, nrows=sample_size)
    else:
        reviews_df = pd.read_csv(REVIEWS_PATH)
        meta_df = pd.read_csv(META_PATH)

    print(f"\nRaw reviews shape: {reviews_df.shape}")
    print(f"Raw metadata shape: {meta_df.shape}")

    reviews_clean = clean_reviews(reviews_df)
    meta_clean = clean_metadata(meta_df)
    merged_df, final_merged_df = merge_data(reviews_clean, meta_clean)

    # Save outputs
    reviews_clean.to_csv(CLEAN_REVIEWS_PATH, index=False)
    meta_clean.to_csv(CLEAN_META_PATH, index=False)
    merged_df.to_csv(MERGED_PATH, index=False)
    final_merged_df.to_csv(FINAL_MERGED_PATH, index=False)

    print("\n=== FINAL SUMMARY ===")
    print(f"Clean reviews: {reviews_clean.shape}")
    print(f"Clean metadata: {meta_clean.shape}")
    print(f"Merged data: {merged_df.shape}")
    print(f"Final usable merged data: {final_merged_df.shape}")

    print("\nSaved files:")
    print(f"→ {CLEAN_REVIEWS_PATH}")
    print(f"→ {CLEAN_META_PATH}")
    print(f"→ {MERGED_PATH}")
    print(f"→ {FINAL_MERGED_PATH}")


if __name__ == "__main__":
    clean_data(sample_size=None)