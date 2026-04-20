import os
import requests
from typing import Optional

_raw_url = os.getenv("API_BASE_URL", "http://localhost:8001")
BASE_URL = _raw_url
TIMEOUT  = 600


def ask(query: str) -> dict:
    r = requests.post(f"{BASE_URL}/ask", json={"query": query}, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def ask_agent(agent: str, query: str) -> dict:
    r = requests.post(f"{BASE_URL}/ask/{agent}", json={"query": query}, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def get_stats() -> Optional[dict]:
    try:
        return requests.get(f"{BASE_URL}/stats", timeout=10).json()
    except Exception:
        return None


def get_history() -> list:
    try:
        return requests.get(f"{BASE_URL}/history", timeout=5).json()
    except Exception:
        return []


def clear_history() -> bool:
    try:
        requests.delete(f"{BASE_URL}/history", timeout=5)
        return True
    except Exception:
        return False


def get_health() -> dict:
    try:
        return requests.get(f"{BASE_URL}/health", timeout=5).json()
    except Exception:
        return {"status": "unreachable", "db": "unknown", "chroma": "unknown"}
