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
    # Empty until a step decides it: classify ("refused"), generate or validate.
    grounding: str
    # Set by the generate step. The model's reasoning is deliberately not kept here.
    answer_model: str | None  # None: no answer-model call was made
    evidence_count: int  # evidence items the answer model saw
    references: list[int]  # evidence numbers added as markers (OCC only)
