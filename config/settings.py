from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)


class Settings:
    # NVIDIA LLM
    NVIDIA_API_KEY: str = os.getenv("NVIDIA_API_KEY", "").strip()
    NVIDIA_MODEL: str = os.getenv("NVIDIA_MODEL", "meta/llama-3.3-70b-instruct").strip()

    # Qwen via NVIDIA endpoints
    QWEN_API_KEY: str = os.getenv("QWEN_API_KEY", "").strip()
    QWEN_MODEL: str = os.getenv("QWEN_MODEL", "qwen/qwen3.5-122b-a10b").strip()

    # Groq LLM
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()

    # SQLite — structured data (products + reviews)
    SQLITE_DB_PATH: str = str(BASE_DIR / "data" / "reviewiq.db")

    # ChromaDB — unstructured data (embeddings)
    CHROMA_STORE_PATH: str = str(BASE_DIR / "data" / "chroma_store")

    # Source CSV
    CSV_PATH: str = str(BASE_DIR / "data" / "processed" / "merged_data1.csv")

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.SQLITE_DB_PATH}"


settings = Settings()