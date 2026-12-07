from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    use_rag: bool = True
    top_k: int | None = Field(default=None, ge=1, le=20)


class Citation(BaseModel):
    n: int
    org: str
    title: str
    url: str


class AskResponse(BaseModel):
    answer: str
    route: str
    citations: list[Citation]
    latency_ms: float
    disclaimer: str = ("MindGuide provides general educational information, not medical advice, "
                       "diagnosis, or treatment.")
