from langgraph.graph import END, START, StateGraph
from qdrant_client import AsyncQdrantClient

from app.llm.base import LlmProvider
from app.retrieval.embedding import EmbeddingProvider
from app.retrieval.rerank import Reranker
from app.workflow.classify import make_classify_node
from app.workflow.generate import make_generate_node
from app.workflow.rerank import make_rerank_node
from app.workflow.retrieve import make_retrieve_node
from app.workflow.rewrite import make_rewrite_node
from app.workflow.safety import PhraseClassifier, SafetyClassifier
from app.workflow.state import WorkflowState
from app.workflow.validate import validate_node


def route_safety(state: WorkflowState) -> str:
    if state["is_unsafe"]:
        return "unsafe"
    return "safe"


def build_workflow(
    client: AsyncQdrantClient,
    provider: EmbeddingProvider,
    llm: LlmProvider,
    reranker: Reranker | None,
    safety: SafetyClassifier | None = None,
    *,
    answer_llm: LlmProvider | None = None,
):
    """Compile the workflow.

    `llm` rewrites the query. `answer_llm` writes the answer; without one, `llm` does
    both.
    """
    graph: StateGraph = StateGraph(WorkflowState)

    # No classifier given: the phrase list alone (source "phrases").
    graph.add_node("classify", make_classify_node(safety or PhraseClassifier()))
    graph.add_node("rewrite", make_rewrite_node(llm))
    graph.add_node("retrieve", make_retrieve_node(client, provider))
    graph.add_node("rerank", make_rerank_node(reranker))
    graph.add_node("generate", make_generate_node(answer_llm or llm))
    graph.add_node("validate", validate_node)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        route_safety,
        {"unsafe": END, "safe": "rewrite"},
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "generate")
    graph.add_edge("generate", "validate")
    graph.add_edge("validate", END)

    return graph.compile()
