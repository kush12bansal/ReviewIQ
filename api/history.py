from collections import deque
from datetime import datetime
from typing import List
from api.models import HistoryEntry

_MAX_HISTORY = 50
_history: deque = deque(maxlen=_MAX_HISTORY)


def add_entry(query: str, answer: str, agents_called: List[str]) -> None:
    _history.appendleft(HistoryEntry(
        query=query,
        answer=answer,
        agents_called=agents_called,
        timestamp=datetime.now().isoformat(timespec="seconds"),
    ))


def get_history() -> List[HistoryEntry]:
    return list(_history)


def clear_history() -> None:
    _history.clear()
