from pydantic import BaseModel, Field, field_validator
from typing import List


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)

    @field_validator("query")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()


class AskResponse(BaseModel):
    answer: str
    agents_called: List[str]
    mcp_tools_called: List[str]
    guardrail_passed: bool
    time_taken: float


class DirectAskResponse(BaseModel):
    answer: str
    time_taken: float


class HealthResponse(BaseModel):
    status: str
    db: str
    chroma: str


class AgentInfo(BaseModel):
    name: str
    description: str
    example: str


class StatsResponse(BaseModel):
    total_reviews: int
    total_products: int
    total_categories: int
    date_range_start: str
    date_range_end: str


class HistoryEntry(BaseModel):
    query: str
    answer: str
    agents_called: List[str]
    timestamp: str
