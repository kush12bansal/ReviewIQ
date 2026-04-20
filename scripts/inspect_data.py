from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).parent.parent

REVIEWS_PATH = BASE_DIR / "data" / "raw" / "data_raw_data_combined_all_reviews.csv"
META_PATH = BASE_DIR / "data" / "raw" / "data_raw_data_combined_all_meta.csv"


def inspect_dataframe(df: pd.DataFrame, name: str, sample_rows: int = 5):
    print(f"\n{'='*20} {name.upper()} {'='*20}")

    print(f"\n=== SHAPE ===")
    print(f"{df.shape[0]:,} rows x {df.shape[1]} columns")

    print("\n=== COLUMNS ===")
    print(df.columns.tolist())

    print("\n=== DATA TYPES ===")
    print(df.dtypes)

    print(f"\n=== SAMPLE ({sample_rows}) ===")
    print(df.head(sample_rows))

    print("\n=== NULL COUNTS ===")
    print(df.isnull().sum().sort_values(ascending=False).head(10))

    if "category" in df.columns:
        print("\n=== CATEGORY DISTRIBUTION ===")
        print(df["category"].value_counts().head(10))

    if "rating" in df.columns:
        print("\n=== RATING DISTRIBUTION ===")
        print(df["rating"].value_counts().sort_index())

    if "text" in df.columns:
        print("\n=== SAMPLE REVIEWS ===")
        for i, text in enumerate(df["text"].dropna().head(3), 1):
            print(f"\n[Review {i}]: {str(text)[:300]}...")

    print(f"\n✓ {name} inspection complete!")


def inspect_data(sample_size: int = 10000):
    print("Loading sample for inspection...")

    reviews_df = pd.read_csv(REVIEWS_PATH, nrows=sample_size)
    meta_df = pd.read_csv(META_PATH, nrows=sample_size)

    inspect_dataframe(reviews_df, "reviews")
    inspect_dataframe(meta_df, "metadata")


if __name__ == "__main__":
    inspect_data()