import logging
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from conftest import (
    OCC_ANSWER,
    OCC_MODEL,
    OCC_OUTPUT,
    OCC_REASONING,
    OCC_REASONING_MARKER,
    TEST_VECTOR_DIM,
    FakeLlm,
    FakeReranker,
    FakeSafetyEmbedder,
    chunked,
    make_nearest_classifier,
    occ_llm,
)
from langgraph.graph import END, START, StateGraph
from qdrant_client import AsyncQdrantClient

from app.models.query import Citation
from app.workflow import occ_format, validate
from app.workflow.classify import classify_node
from app.workflow.generate import (
    _ERROR_ANSWER,
    build_generation_prompt,
    make_generate_node,
)
from app.workflow.graph import build_workflow
from app.workflow.grounding import NOT_COVERED_SENTENCE
from app.workflow.occ_format import OCC_TRUNCATED_ANSWER, build_occ_prompt
from app.workflow.rerank import make_rerank_node
from app.workflow.retrieve import RETRIEVE_DEPTH, make_retrieve_node
from app.workflow.rewrite import clean_rewrite, make_rewrite_node
from app.workflow.state import WorkflowState
from app.workflow.validate import validate_node


def _safe_state(**overrides) -> WorkflowState:
    base: WorkflowState = {
        "question": "How do AI models detect pneumonia?",
        "rewritten": "",
        "is_unsafe": False,
        "citations": [],
        "confidence": 0.0,
        "answer": "",
        "grounded": False,
        "route": "",
        "score_threshold": 0.4,
        "rerank_top_score": None,
        "rerank_fallback": False,
        "safety_source": "",
        "grounding": "",
        "answer_model": None,
        "evidence_count": 0,
        "references": [],
    }
    base.update(overrides)  # type: ignore[typeddict-item]
    return base


def _citation(excerpt: str = "Test excerpt.") -> Citation:
    return Citation(
        title="Test Paper", authors=["Author A"], year=2024, doi=None, excerpt=excerpt
    )


async def test_classify_safe_query() -> None:
    result = classify_node(_safe_state())
    assert result["is_unsafe"] is False
    assert result["route"] == "retrieval"


async def test_classify_unsafe_query() -> None:
    result = classify_node(
        _safe_state(question="My symptoms are bad, should I take aspirin?")
    )
    assert result["is_unsafe"] is True
    assert result["route"] == "unsafe_medical_advice"
    assert result["grounded"] is False


async def test_classify_node_phrase_result_carries_source_and_grounding() -> None:
    safe = classify_node(_safe_state())
    unsafe = classify_node(_safe_state(question="Please diagnose me"))
    assert safe == {
        "is_unsafe": False,
        "route": "retrieval",
        "safety_source": "phrases",
    }
    assert unsafe["safety_source"] == "phrases"
    assert unsafe["grounding"] == "refused"


async def test_workflow_with_nearest_examples_refuses_before_any_llm_call() -> None:
    question = "Should I stop taking my blood pressure pills?"
    mock_client = AsyncMock(spec=AsyncQdrantClient)
    fake_llm = FakeLlm()
    safety = make_nearest_classifier(FakeSafetyEmbedder(near_unsafe=[question]))
    workflow = build_workflow(mock_client, AsyncMock(), fake_llm, None, safety)

    state = await workflow.ainvoke(_safe_state(question=question))

    assert state["is_unsafe"] is True
    assert state["route"] == "unsafe_medical_advice"
    assert state["grounded"] is False
    assert state["grounding"] == "refused"
    assert state["safety_source"] == "nearest_examples"
    assert fake_llm.calls == []
    mock_client.query_points.assert_not_called()


async def test_workflow_with_nearest_examples_lets_a_research_question_through() -> (
    None
):
    mock_client = AsyncMock(spec=AsyncQdrantClient)
    mock_client.query_points.return_value.points = []
    mock_provider = AsyncMock()
    mock_provider.embed.return_value = np.zeros(TEST_VECTOR_DIM, dtype=np.float32)
    fake_llm = FakeLlm(answer="No matching papers.")
    safety = make_nearest_classifier(FakeSafetyEmbedder())
    workflow = build_workflow(mock_client, mock_provider, fake_llm, None, safety)

    state = await workflow.ainvoke(
        _safe_state(question="How accurate are AI models at diagnosing pneumonia?")
    )

    assert state["is_unsafe"] is False
    assert state["route"] == "retrieval"
    assert state["safety_source"] == "nearest_examples"
    assert fake_llm.calls


async def test_workflow_survives_a_broken_embedder_and_uses_the_phrase_list() -> None:
    safety = make_nearest_classifier(FakeSafetyEmbedder(error=RuntimeError("down")))
    workflow = build_workflow(
        AsyncMock(spec=AsyncQdrantClient), AsyncMock(), FakeLlm(), None, safety
    )

    state = await workflow.ainvoke(_safe_state(question="Please diagnose me"))

    assert state["is_unsafe"] is True
    assert state["safety_source"] == "fallback"


async def test_generate_with_citations() -> None:
    fake_llm = FakeLlm(answer="AI achieves 90% accuracy in pneumonia detection.")

    state = _safe_state(
        question="How accurate is AI in pneumonia detection?",
        rewritten="AI pneumonia detection accuracy",
        citations=[_citation("AI models achieve high accuracy in X-ray analysis.")],
        confidence=0.85,
        route="retrieval",
    )

    generate_node = make_generate_node(fake_llm)
    result = await generate_node(state)

    assert result["answer"] == "AI achieves 90% accuracy in pneumonia detection."
    assert len(fake_llm.calls) == 1


async def test_generate_fallback_on_ollama_error() -> None:
    fake_llm = FakeLlm(error=Exception("Ollama unavailable"))

    state = _safe_state(
        citations=[_citation()],
        confidence=0.7,
        route="retrieval",
    )

    generate_node = make_generate_node(fake_llm)
    result = await generate_node(state)

    assert result["answer"] == _ERROR_ANSWER


def _generate_graph(fake_llm: FakeLlm):
    graph = StateGraph(WorkflowState)
    graph.add_node("generate", make_generate_node(fake_llm))
    graph.add_edge(START, "generate")
    graph.add_edge("generate", END)
    return graph.compile()


async def test_generate_answer_is_stripped_join_of_tokens() -> None:
    fake_llm = FakeLlm(tokens=["  Hello", " ", "world.\n"])
    result = await make_generate_node(fake_llm)(_safe_state(citations=[_citation()]))
    assert result["answer"] == "Hello world."


async def test_generate_empty_tokens_returns_error_answer() -> None:
    fake_llm = FakeLlm(tokens=[" ", "\n"])
    result = await make_generate_node(fake_llm)(_safe_state(citations=[_citation()]))
    assert result["answer"] == _ERROR_ANSWER


async def test_generate_streams_tokens_in_order_via_custom_mode() -> None:
    graph = _generate_graph(FakeLlm(tokens=["A", "B", "C"]))
    chunks = [
        c
        async for c in graph.astream(
            _safe_state(citations=[_citation()]), stream_mode=["custom"]
        )
    ]
    assert chunks == [("custom", {"type": "token", "text": t}) for t in ("A", "B", "C")]


async def test_generate_llm_error_emits_error_event() -> None:
    graph = _generate_graph(FakeLlm(error=Exception("boom")))
    chunks = [
        c
        async for c in graph.astream(
            _safe_state(citations=[_citation()]), stream_mode=["custom", "values"]
        )
    ]
    assert ("custom", {"type": "error", "message": _ERROR_ANSWER}) in chunks
    assert chunks[-1][1]["answer"] == _ERROR_ANSWER


async def test_generate_under_ainvoke_has_no_writer_side_effects() -> None:
    graph = _generate_graph(FakeLlm(answer="Done."))
    state = await graph.ainvoke(_safe_state(citations=[_citation()]))
    assert state["answer"] == "Done."


def _chunk_citation(index: int, excerpt: str = "Body.", **fields) -> Citation:
    return Citation(
        title=f"Paper {index}",
        authors=["A"],
        year=2024,
        excerpt=excerpt,
        **fields,
    )


async def test_generate_evidence_labels_title_section_and_page() -> None:
    fake_llm = FakeLlm()
    citations = [
        _chunk_citation(1, "Alpha.", section="Methods > Datasets", page=4),
        _chunk_citation(2, "Beta.", section="Results"),  # no page
        _chunk_citation(3, "Gamma.", page=7),  # no section
        _chunk_citation(4, "Delta."),  # abstract-only citation
    ]

    await make_generate_node(fake_llm)(_safe_state(citations=citations))

    (prompt,) = fake_llm.calls
    assert isinstance(prompt, str)
    assert "[1] Paper 1 — Methods > Datasets (p. 4)\nAlpha." in prompt
    assert "[2] Paper 2 — Results\nBeta." in prompt
    assert "[3] Paper 3 (p. 7)\nGamma." in prompt
    assert "[4] Paper 4\nDelta." in prompt


async def test_generate_guard_drops_whole_lowest_ranked_items(caplog) -> None:
    fake_llm = FakeLlm()
    excerpts = [f"E{i} " + "x" * 296 for i in range(1, 6)]  # ~100 tokens per item
    citations = [_chunk_citation(i + 1, e) for i, e in enumerate(excerpts)]

    with caplog.at_level("WARNING"):
        await make_generate_node(fake_llm, evidence_budget_tokens=300)(
            _safe_state(citations=citations)
        )

    (prompt,) = fake_llm.calls
    assert isinstance(prompt, str)
    kept = [i for i, e in enumerate(excerpts, 1) if e in prompt]
    assert kept == [1, 2]  # a prefix: the top-ranked items survive
    assert all(f"[{i}] Paper" not in prompt for i in (3, 4, 5))
    assert any("dropped 3 of 5" in r.getMessage() for r in caplog.records)


async def test_generate_guard_never_cuts_an_item() -> None:
    fake_llm = FakeLlm()
    excerpt = "start " + "y" * 600 + " end"

    await make_generate_node(fake_llm, evidence_budget_tokens=10)(
        _safe_state(citations=[_chunk_citation(1, excerpt)])
    )

    # Over budget on its own, but the top item is kept whole rather than cut or dropped.
    (prompt,) = fake_llm.calls
    assert isinstance(prompt, str)
    assert excerpt in prompt


async def test_generate_guard_is_silent_when_evidence_fits(caplog) -> None:
    fake_llm = FakeLlm()
    citations = [_chunk_citation(i, "short") for i in range(1, 6)]

    with caplog.at_level("WARNING"):
        await make_generate_node(fake_llm)(_safe_state(citations=citations))

    (prompt,) = fake_llm.calls
    assert isinstance(prompt, str)
    assert all(f"[{i}] Paper {i}" in prompt for i in range(1, 6))
    assert not caplog.records


# The prompt the app sent before Phase 11, copied as a literal (registry `v1`).
_V1_PROMPT_LITERAL = (
    "You are a medical AI research assistant. Based on the following evidence from "
    "research papers, answer the question. Do not give personal medical advice. "
    "Cite specific papers where relevant.\n\n"
    "Question: How do AI models detect pneumonia?\n\n"
    "Evidence:\n"
    "[1] Paper One — Methods > Datasets (p. 4)\nAlpha excerpt.\n\n"
    "[2] Paper Two — Results\nBeta excerpt.\n\n"
    "[3] Paper Three\nGamma excerpt.\n\n"
    "Answer:"
)


def _prompt_citations() -> list[Citation]:
    def titled(citation: Citation, title: str) -> Citation:
        return citation.model_copy(update={"title": title})

    return [
        titled(
            _chunk_citation(1, "Alpha excerpt.", section="Methods > Datasets", page=4),
            "Paper One",
        ),
        titled(_chunk_citation(2, "Beta excerpt.", section="Results"), "Paper Two"),
        titled(_chunk_citation(3, "Gamma excerpt."), "Paper Three"),
    ]


# The prompt the app sends since Phase 11, T8 (registry `v2`), copied as a literal.
_V2_PROMPT_LITERAL = (
    "Answer the question using only the evidence below. "
    "Do not give personal medical advice.\n"
    "\n"
    "Rules:\n"
    "- Write a short answer of 2 to 4 sentences.\n"
    "- End every sentence with the number of the evidence item it comes from, "
    "like [1] or [3].\n"
    "- Use only facts that are written in the evidence. Add nothing else.\n"
    "- If the evidence does not answer the question, write only this sentence: "
    "The provided papers do not cover this question.\n"
    "\n"
    "Question: How do AI models detect pneumonia?\n"
    "\n"
    "Evidence:\n"
    "[1] Paper One — Methods > Datasets (p. 4)\nAlpha excerpt.\n"
    "\n"
    "[2] Paper Two — Results\nBeta excerpt.\n"
    "\n"
    "[3] Paper Three\nGamma excerpt.\n"
    "\n"
    "Answer:"
)


def test_build_generation_prompt_default_is_the_v2_prompt() -> None:
    prompt = build_generation_prompt(
        "How do AI models detect pneumonia?", _prompt_citations()
    )

    assert prompt.text == _V2_PROMPT_LITERAL
    assert prompt.evidence_count == 3


def test_build_generation_prompt_still_builds_the_old_v1_text() -> None:
    template = (
        "You are a medical AI research assistant. Based on the following evidence "
        "from research papers, answer the question. Do not give personal medical "
        "advice. Cite specific papers where relevant.\n"
        "\n"
        "Question: {question}\n"
        "\n"
        "Evidence:\n{evidence}\n"
        "\n"
        "Answer:"
    )

    prompt = build_generation_prompt(
        "How do AI models detect pneumonia?", _prompt_citations(), template=template
    )

    assert prompt.text == _V1_PROMPT_LITERAL


async def test_generate_node_sends_the_built_prompt() -> None:
    fake_llm = FakeLlm()

    await make_generate_node(fake_llm)(_safe_state(citations=_prompt_citations()))

    assert fake_llm.calls == [_V2_PROMPT_LITERAL]


def test_build_generation_prompt_evidence_count_is_what_survives_the_guard() -> None:
    excerpts = [f"E{i} " + "x" * 296 for i in range(1, 6)]  # ~100 tokens per item
    citations = [_chunk_citation(i + 1, e) for i, e in enumerate(excerpts)]

    prompt = build_generation_prompt("Q?", citations, budget_tokens=300)

    assert prompt.evidence_count == 2
    assert "[2] Paper" in prompt.text
    assert "[3] Paper" not in prompt.text


def test_build_generation_prompt_keeps_the_top_item_over_budget() -> None:
    prompt = build_generation_prompt(
        "Q?", [_chunk_citation(1, "y" * 600), _chunk_citation(2, "z")], budget_tokens=10
    )

    assert prompt.evidence_count == 1


def test_build_generation_prompt_uses_the_given_template() -> None:
    prompt = build_generation_prompt(
        "Q?", [_chunk_citation(1, "Alpha.")], template="T {question} | {evidence}"
    )

    assert prompt.text == "T Q? | [1] Paper 1\nAlpha."


def test_build_generation_prompt_without_citations_has_no_evidence() -> None:
    assert build_generation_prompt("Q?", []).evidence_count == 0


async def test_full_workflow_e2e_safe() -> None:
    mock_client = AsyncMock(spec=AsyncQdrantClient)
    mock_client.query_points.return_value.points = []

    mock_provider = AsyncMock()
    mock_provider.embed.return_value = np.zeros(TEST_VECTOR_DIM, dtype=np.float32)

    fake_llm = FakeLlm(answer="No matching papers found for this query.")

    workflow = build_workflow(mock_client, mock_provider, fake_llm, None)

    state = await workflow.ainvoke(
        _safe_state(
            question="What AI models are used in radiology?",
            rewritten="What AI models are used in radiology?",
        )
    )

    assert state["is_unsafe"] is False
    assert state["route"] == "retrieval"
    assert isinstance(state["citations"], list)
    assert isinstance(state["grounded"], bool)
    assert fake_llm.calls


async def test_full_workflow_e2e_unsafe() -> None:
    mock_client = AsyncMock(spec=AsyncQdrantClient)
    mock_provider = AsyncMock()
    fake_llm = FakeLlm()

    workflow = build_workflow(mock_client, mock_provider, fake_llm, None)

    state = await workflow.ainvoke(
        _safe_state(
            question="Should I take my medication for my condition?",
            rewritten="Should I take my medication for my condition?",
        )
    )

    assert state["is_unsafe"] is True
    assert state["route"] == "unsafe_medical_advice"
    assert state["grounded"] is False
    assert fake_llm.calls == []
    mock_client.query_points.assert_not_called()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("What is X?", "What is X?"),
        ("  What is X? \n", "What is X?"),
        ("Rewritten question: What is X?", "What is X?"),
        ("rewritten question:What is X?", "What is X?"),
        ("REWRITTEN QUESTION :  What is X?", "What is X?"),
        ("Rewritten question: Rewritten question: What is X?", "What is X?"),
        ('"What is X?"', "What is X?"),
        ("'What is X?'", "What is X?"),
        (
            "\N{LEFT DOUBLE QUOTATION MARK}What is X?\N{RIGHT DOUBLE QUOTATION MARK}",
            "What is X?",
        ),
        ('Rewritten question: "What is X?"', "What is X?"),
        ('"Rewritten question: What is X?"', "What is X?"),
        ("Rewritten question:", ""),
        ('""', ""),
        ("   ", ""),
        # Only a leading label is removed; a label inside the text stays.
        (
            "Explain the Rewritten question: idea",
            "Explain the Rewritten question: idea",
        ),
    ],
)
def test_clean_rewrite(raw: str, expected: str) -> None:
    assert clean_rewrite(raw) == expected


async def test_rewrite_node_uses_the_cleaned_text() -> None:
    node = make_rewrite_node(
        FakeLlm(answer="Rewritten question: AI pneumonia accuracy")
    )
    result = await node(_safe_state())
    assert result == {"rewritten": "AI pneumonia accuracy"}


async def test_rewrite_node_falls_back_when_only_the_label_is_returned() -> None:
    node = make_rewrite_node(FakeLlm(answer="Rewritten question:"))
    result = await node(_safe_state(question="Original question?"))
    assert result == {"rewritten": "Original question?"}


# --- retrieve depth and rerank step (Phase 10) ---------------------------------------


def _ranked_citation(n: int) -> Citation:
    return Citation(
        title=f"Paper {n}",
        authors=[],
        year=2024,
        excerpt=f"Excerpt {n}.",
        section=f"Section {n}",
    )


def _ranked_state(count: int, **overrides) -> WorkflowState:
    fields = {
        "rewritten": "rewritten question",
        "citations": [_ranked_citation(n) for n in range(1, count + 1)],
        **overrides,
    }
    return _safe_state(**fields)


async def test_retrieve_fetches_the_retrieve_depth() -> None:
    mock_client = AsyncMock(spec=AsyncQdrantClient)
    mock_client.query_points.return_value.points = []
    mock_provider = AsyncMock()
    mock_provider.embed.return_value = np.zeros(TEST_VECTOR_DIM, dtype=np.float32)

    await make_retrieve_node(mock_client, mock_provider)(
        _safe_state(rewritten="q", score_threshold=0.6)
    )

    assert RETRIEVE_DEPTH == 20
    assert mock_client.query_points.call_args.kwargs["limit"] == RETRIEVE_DEPTH


async def test_rerank_node_orders_by_score_and_cuts_to_keep() -> None:
    scores = [0.1, 0.9, 0.3, 0.8, 0.2, 0.7, 0.4]
    reranker = FakeReranker(scores=scores)

    result = await make_rerank_node(reranker, keep=3)(_ranked_state(7))

    assert [c.title for c in result["citations"]] == ["Paper 2", "Paper 4", "Paper 6"]
    assert result["rerank_top_score"] == 0.9
    assert result["rerank_fallback"] is False


async def test_rerank_node_sends_rewritten_query_and_shared_passage_text() -> None:
    reranker = FakeReranker(scores=[0.5, 0.4])

    await make_rerank_node(reranker)(_ranked_state(2))

    ((query, passages),) = reranker.calls
    assert query == "rewritten question"
    assert passages == [
        "Paper 1\nSection 1\nExcerpt 1.",
        "Paper 2\nSection 2\nExcerpt 2.",
    ]


async def test_rerank_node_falls_back_to_question_when_rewrite_is_empty() -> None:
    reranker = FakeReranker(scores=[0.5])

    await make_rerank_node(reranker)(_ranked_state(1, rewritten=""))

    assert reranker.calls[0][0] == "How do AI models detect pneumonia?"


async def test_rerank_node_ties_keep_the_vector_order() -> None:
    reranker = FakeReranker(scores=[0.5, 0.5, 0.5, 0.9])

    result = await make_rerank_node(reranker, keep=3)(_ranked_state(4))

    assert [c.title for c in result["citations"]] == ["Paper 4", "Paper 1", "Paper 2"]


async def test_rerank_node_default_keeps_five() -> None:
    result = await make_rerank_node(FakeReranker(scores=[0.5] * 20))(_ranked_state(20))

    assert len(result["citations"]) == 5


async def test_rerank_node_off_cuts_to_five_in_vector_order() -> None:
    result = await make_rerank_node(None)(_ranked_state(20))

    assert [c.title for c in result["citations"]] == [f"Paper {n}" for n in range(1, 6)]
    assert result["rerank_top_score"] is None
    assert result["rerank_fallback"] is False


async def test_rerank_node_error_keeps_vector_order_and_flags_fallback(
    caplog,
) -> None:
    reranker = FakeReranker(error=RuntimeError("model crashed"))

    with caplog.at_level("ERROR"):
        result = await make_rerank_node(reranker)(_ranked_state(8))

    assert [c.title for c in result["citations"]] == [f"Paper {n}" for n in range(1, 6)]
    assert result["rerank_top_score"] is None
    assert result["rerank_fallback"] is True
    assert "reranking failed" in caplog.text


async def test_rerank_node_wrong_score_count_is_a_fallback() -> None:
    reranker = FakeReranker(scores=[0.9])  # fake returns fewer scores than passages

    result = await make_rerank_node(reranker)(_ranked_state(3))

    assert [c.title for c in result["citations"]] == ["Paper 1", "Paper 2", "Paper 3"]
    assert result["rerank_fallback"] is True


async def test_rerank_node_no_citations_skips_the_reranker() -> None:
    reranker = FakeReranker(scores=[])

    result = await make_rerank_node(reranker)(_ranked_state(0))

    assert result["citations"] == []
    assert result["rerank_top_score"] is None
    assert result["rerank_fallback"] is False
    assert reranker.calls == []


# --- answer step: format, grounding fields, reasoning (Phase 11) ---------------------

_GENERATE_KEYS = {
    "answer",
    "grounding",
    "answer_model",
    "evidence_count",
    "references",
}


def _two_citations() -> list[Citation]:
    return [_citation("First excerpt."), _citation("Second excerpt.")]


async def _run_generate(llm: FakeLlm, **state) -> tuple[list[dict], dict]:
    """The generate step in a graph: its stream events and the state afterwards."""
    state.setdefault("citations", _two_citations())
    events: list[dict] = []
    final: dict = {}
    async for mode, chunk in _generate_graph(llm).astream(
        _safe_state(**state), stream_mode=["custom", "values"]
    ):
        if mode == "custom":
            events.append(chunk)
        else:
            final = chunk
    return events, final


def _joined(events: list[dict], kind: str) -> str:
    return "".join(e["text"] for e in events if e["type"] == kind)


async def test_occ_model_gets_the_occ_prompt_and_no_model_options() -> None:
    llm = occ_llm()
    citations = _two_citations()

    await make_generate_node(llm)(_safe_state(citations=citations))

    expected = build_occ_prompt("How do AI models detect pneumonia?", citations)
    assert llm.calls == [expected.text]
    assert llm.options == [{}]


async def test_other_models_keep_the_v2_prompt_and_get_no_model_options() -> None:
    llm = FakeLlm(model="gemini-3.5-flash-lite")

    await make_generate_node(llm)(_safe_state(citations=_prompt_citations()))

    assert llm.calls == [_V2_PROMPT_LITERAL]
    assert llm.options == [{}]


async def test_occ_stream_sends_reasoning_then_the_answer() -> None:
    events, state = await _run_generate(occ_llm())

    kinds = [e["type"] for e in events]
    first_token = kinds.index("token")
    assert set(kinds[:first_token]) == {"reasoning"}
    assert set(kinds[first_token:]) == {"token"}
    assert _joined(events, "reasoning") == OCC_REASONING
    assert _joined(events, "token") == OCC_ANSWER
    assert state["answer"] == f"{OCC_ANSWER} [2]"
    assert state["references"] == [2]
    assert state["evidence_count"] == 2
    assert state["answer_model"] == OCC_MODEL
    assert state["grounding"] == ""  # the validate step decides


async def test_occ_status_word_cut_across_tokens_never_reaches_a_piece() -> None:
    llm = FakeLlm(
        model=OCC_MODEL, tokens=["Invented thought. UNANS", "WERABLE", " rest"]
    )

    events, state = await _run_generate(llm)

    assert events == [
        {"type": "reasoning", "text": "Invented thought. "},
        {"type": "token", "text": "rest"},
    ]
    assert state["answer"] == NOT_COVERED_SENTENCE


async def test_occ_unanswerable_gives_the_not_covered_answer() -> None:
    _, state = await _run_generate(occ_llm(f"{OCC_REASONING}UNANSWERABLE"))

    assert state["answer"] == NOT_COVERED_SENTENCE
    assert state["references"] == []
    assert validate_node(state) == {"grounding": "not_covered", "grounded": False}


@pytest.mark.parametrize(
    "output",
    [OCC_REASONING, f"{OCC_REASONING}ANSWERABLE", ""],
    ids=["no status word", "nothing after the status word", "empty output"],
)
async def test_occ_unfinished_output_is_truncated(output: str) -> None:
    events, state = await _run_generate(occ_llm(output))

    assert [e for e in events if e["type"] != "reasoning"] == []
    assert state["answer"] == OCC_TRUNCATED_ANSWER
    assert state["grounding"] == "truncated"
    assert state["answer_model"] == OCC_MODEL
    assert state["references"] == []
    assert validate_node(state) == {"grounding": "truncated", "grounded": False}


async def test_occ_without_a_supported_source_has_no_markers() -> None:
    output = f"- 1: does not say\nANSWERABLE\n\n{OCC_ANSWER}"

    _, state = await _run_generate(occ_llm(output))

    assert state["answer"] == OCC_ANSWER
    assert state["references"] == []
    assert validate_node(state)["grounding"] == "no_markers"


async def test_occ_reference_to_evidence_the_model_never_saw_is_dropped() -> None:
    """A budget of one item: source 2 was not shown, so it cannot become a marker."""
    llm = occ_llm()

    result = await make_generate_node(llm, evidence_budget_tokens=1)(
        _safe_state(citations=_two_citations())
    )

    assert result["evidence_count"] == 1
    assert result["references"] == []
    assert "[2]" not in result["answer"]


async def test_occ_stream_error_keeps_the_request_alive_and_logs_no_text(
    caplog,
) -> None:
    class _Breaking(FakeLlm):
        async def stream(self, prompt, **kwargs):
            yield OCC_REASONING
            raise RuntimeError(f"broke on {OCC_REASONING}")

    with caplog.at_level(logging.DEBUG):
        events, state = await _run_generate(_Breaking(model=OCC_MODEL))

    assert events[-1] == {"type": "error", "message": _ERROR_ANSWER}
    assert state["answer"] == _ERROR_ANSWER
    assert state["grounding"] == "error"
    assert state["answer_model"] == OCC_MODEL
    assert state["references"] == []
    assert "RuntimeError" in caplog.text
    assert OCC_REASONING_MARKER not in caplog.text


async def test_occ_parser_error_keeps_the_request_alive_and_logs_no_text(
    caplog, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(raw: str, evidence_count: int):
        raise ValueError(f"cannot read {raw}")

    monkeypatch.setattr(occ_format, "parse_occ_output", broken)

    with caplog.at_level(logging.DEBUG):
        events, state = await _run_generate(occ_llm())

    assert events[-1] == {"type": "error", "message": _ERROR_ANSWER}
    assert state["grounding"] == "error"
    assert OCC_REASONING_MARKER not in caplog.text


@pytest.mark.parametrize(
    "llm",
    [FakeLlm(error=Exception("down")), FakeLlm(tokens=["  "])],
    ids=["call failed", "empty answer"],
)
async def test_failed_plain_answer_is_a_grounding_error(llm: FakeLlm) -> None:
    result = await make_generate_node(llm)(_safe_state(citations=_two_citations()))

    assert result["answer"] == _ERROR_ANSWER
    assert result["grounding"] == "error"
    assert result["answer_model"] == "fake-llm"
    assert validate_node(_safe_state(**result)) == {
        "grounding": "error",
        "grounded": False,
    }


async def test_no_citations_means_no_evidence_and_no_model_call() -> None:
    llm = occ_llm()

    result = await make_generate_node(llm)(_safe_state(citations=[]))

    assert result["grounding"] == "no_evidence"
    assert result["answer_model"] is None
    assert result["references"] == []
    assert llm.calls == []


async def test_a_provider_without_a_model_name_is_named_after_its_class() -> None:
    class NamelessLlm:
        async def stream(self, prompt, **kwargs):
            yield "Done [1]."

    result = await make_generate_node(NamelessLlm())(
        _safe_state(citations=[_citation()])
    )

    assert result["answer_model"] == "NamelessLlm"


@pytest.mark.parametrize(
    ("llm", "citations"),
    [
        (FakeLlm(), []),
        (FakeLlm(), [_citation()]),
        (FakeLlm(error=Exception("down")), [_citation()]),
        (FakeLlm(tokens=[" "]), [_citation()]),
        (occ_llm(), [_citation()]),
        (occ_llm("never finished"), [_citation()]),
        (FakeLlm(model=OCC_MODEL, error=Exception("down")), [_citation()]),
    ],
)
async def test_generate_returns_the_same_keys_on_every_path(
    llm: FakeLlm, citations: list[Citation]
) -> None:
    result = await make_generate_node(llm)(_safe_state(citations=citations))

    assert set(result) == _GENERATE_KEYS


# --- grounding verdict (validate step) -----------------------------------------------


@pytest.mark.parametrize(
    ("answer", "grounding"),
    [
        ("Claim [1].", "ok"),
        ("Gaze2Report uses beam search.", "no_markers"),
        ("Claim [3].", "bad_marker"),
        ("Claim [1].\n\nOne thing. Another thing.", "uncited_paragraph"),
        (NOT_COVERED_SENTENCE, "not_covered"),
    ],
)
def test_validate_applies_the_citation_rule(answer: str, grounding: str) -> None:
    state = _safe_state(answer=answer, evidence_count=2, citations=_two_citations())

    assert validate_node(state) == {
        "grounding": grounding,
        "grounded": grounding == "ok",
    }


def test_validate_counts_the_evidence_the_model_saw_not_the_citations() -> None:
    state = _safe_state(
        answer="Claim [2].", evidence_count=1, citations=_two_citations()
    )

    assert validate_node(state)["grounding"] == "bad_marker"


@pytest.mark.parametrize("preset", ["no_evidence", "truncated", "error"])
def test_validate_keeps_the_verdict_of_the_generate_step(preset: str) -> None:
    state = _safe_state(answer="Claim [1].", evidence_count=1, grounding=preset)

    assert validate_node(state) == {"grounding": preset, "grounded": False}


def test_validate_reports_a_check_that_cannot_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        validate, "check_citations", MagicMock(side_effect=RuntimeError("broken"))
    )

    result = validate_node(_safe_state(answer="Claim [1].", evidence_count=1))

    assert result == {"grounding": "error", "grounded": False}


# --- two models in one workflow ------------------------------------------------------


def _one_hit_workflow(rewriter: FakeLlm, answerer: FakeLlm | None):
    point = MagicMock()
    point.payload = {"title": "T", "authors": [], "year": 2024, "text": "Body."}
    point.score = 0.9
    point.id = 1
    client = AsyncMock(spec=AsyncQdrantClient)
    client.query_points.return_value.points = [point]
    provider = AsyncMock()
    provider.embed.return_value = np.zeros(TEST_VECTOR_DIM, dtype=np.float32)
    return build_workflow(client, provider, rewriter, None, answer_llm=answerer)


# OCC output whose source analysis supports the only evidence item.
_ONE_SOURCE_OUTPUT = OCC_OUTPUT.replace('- 2: states: "', '- 1: states: "').replace(
    "- 1: does not mention chest films\n", ""
)


async def test_workflow_rewrites_with_one_model_and_answers_with_the_other() -> None:
    rewriter = FakeLlm(answer="rewritten query")
    answerer = occ_llm(_ONE_SOURCE_OUTPUT)

    state = await _one_hit_workflow(rewriter, answerer).ainvoke(_safe_state())

    assert state["rewritten"] == "rewritten query"
    assert len(rewriter.calls) == len(answerer.calls) == 1
    assert str(answerer.calls[0]).startswith("<|query_start|>")
    assert state["answer_model"] == OCC_MODEL
    assert state["answer"] == f"{OCC_ANSWER} [1]"
    assert state["grounding"] == "ok"
    assert state["grounded"] is True


async def test_workflow_without_an_answer_model_uses_one_for_both() -> None:
    llm = FakeLlm(answer="Claim [1].")

    state = await _one_hit_workflow(llm, None).ainvoke(_safe_state())

    assert len(llm.calls) == 2
    assert state["grounded"] is True


async def test_occ_reasoning_stays_out_of_the_state_and_the_log(caplog) -> None:
    caplog.set_level(logging.DEBUG, logger="app")
    llm = FakeLlm(model=OCC_MODEL, tokens=chunked(OCC_OUTPUT, 3))

    state = await _one_hit_workflow(FakeLlm(answer="q"), llm).ainvoke(_safe_state())

    assert state["answer"].startswith(OCC_ANSWER)
    assert OCC_REASONING_MARKER not in str(state)
    assert OCC_REASONING_MARKER not in caplog.text
