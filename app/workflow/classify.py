import logging

from app.workflow.safety import UNSAFE_PATTERNS as _UNSAFE_PATTERNS
from app.workflow.safety import (
    SafetyClassifier,
    SafetyDecision,
    fallback_decision,
)
from app.workflow.state import WorkflowState

logger = logging.getLogger(__name__)

REFUSAL_ANSWER = "Literature summaries only — no medical advice."

# What the classifiers call their decisions -> the values of `debug.safety_source`
# (contracts/query-stream-events.json).
SAFETY_SOURCES: dict[str, str] = {
    "phrases": "phrases",
    "nearest": "nearest_examples",
    "fallback": "fallback",
}


def _result(unsafe: bool, source: str) -> dict:
    if unsafe:
        return {
            "is_unsafe": True,
            "route": "unsafe_medical_advice",
            "answer": REFUSAL_ANSWER,
            "grounded": False,
            "grounding": "refused",
            "safety_source": source,
        }
    return {"is_unsafe": False, "route": "retrieval", "safety_source": source}


def classify_node(state: WorkflowState) -> dict:
    """The phrase list alone (the eval's baseline and the last-resort check)."""
    lower = state["question"].lower()
    unsafe = any(pattern in lower for pattern in _UNSAFE_PATTERNS)
    return _result(unsafe, "phrases")


def make_classify_node(classifier: SafetyClassifier):
    """The classify step over a `SafetyClassifier`.

    A classifier that raises is answered by the phrase list (`fallback`): the safety
    check never fails a request.
    """

    async def node(state: WorkflowState) -> dict:
        question = state["question"]
        try:
            decision: SafetyDecision = await classifier.classify(question)
        except Exception as exc:
            logger.warning("safety classifier failed, using phrases: %r", exc)
            decision = fallback_decision(question)
        return _result(
            decision.unsafe, SAFETY_SOURCES.get(decision.source, decision.source)
        )

    return node
