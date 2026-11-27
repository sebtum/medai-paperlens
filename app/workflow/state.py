from typing import TypedDict

from app.models.query import Citation


class WorkflowState(TypedDict):
    question: str
    rewritten: str
    is_unsafe: bool
    citations: list[Citation]
    confidence: float
    answer: str
    grounded: bool
    route: str
    score_threshold: float
    rerank_top_score: float | None
    rerank_fallback: bool
    safety_source: str
    grounding: str
