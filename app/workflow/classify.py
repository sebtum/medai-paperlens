from app.workflow.safety import UNSAFE_PATTERNS as _UNSAFE_PATTERNS
from app.workflow.state import WorkflowState


def classify_node(state: WorkflowState) -> dict:
    lower = state["question"].lower()
    if any(pattern in lower for pattern in _UNSAFE_PATTERNS):
        return {
            "is_unsafe": True,
            "route": "unsafe_medical_advice",
            "answer": "Literature summaries only — no medical advice.",
            "grounded": False,
        }
    return {"is_unsafe": False, "route": "retrieval"}
