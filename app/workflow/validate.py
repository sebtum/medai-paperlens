import logging

from app.workflow.grounding import check_citations
from app.workflow.state import WorkflowState

logger = logging.getLogger(__name__)


def validate_node(state: WorkflowState) -> dict:
    """The grounding verdict: `grounded` is true only when `grounding` is "ok".

    The generate step has already set it when there is nothing to check (no evidence,
    a truncated or failed answer). Otherwise the citation rule judges the answer
    against the evidence items the model saw. A check that cannot run gives "error";
    it never fails the request.
    """
    grounding = state["grounding"]
    if not grounding:
        try:
            grounding = check_citations(state["answer"], state["evidence_count"]).status
        except Exception:
            logger.exception("validate_node: the citation rule could not run")
            grounding = "error"
    return {"grounding": grounding, "grounded": grounding == "ok"}
