import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from asgi_lifespan import LifespanManager
from conftest import (
    OCC_ANSWER,
    OCC_MODEL,
    OCC_REASONING,
    OCC_REASONING_MARKER,
    TEST_VECTOR_DIM,
    FakeLlm,
    FakeReranker,
    FakeSafetyEmbedder,
    make_nearest_classifier,
    occ_llm,
)
from conftest import parse_sse as _parse_sse
from httpx import ASGITransport, AsyncClient, Response

from app.llm.factory import get_answer_llm_provider, get_llm_provider
from app.main import app
from app.retrieval import rerank
from app.retrieval.client import get_async_client
from app.retrieval.embedding import get_embedding_provider
from app.retrieval.rerank import Reranker, get_reranker
from app.workflow import graph
from app.workflow.generate import _ERROR_ANSWER
from app.workflow.grounding import NOT_COVERED_SENTENCE
from app.workflow.occ_format import OCC_TRUNCATED_ANSWER
from app.workflow.safety import SafetyClassifier, get_safety_classifier

_QUESTION = "How does AI perform in radiology?"


def _point(score: float = 0.88, title: str = "Radiology AI") -> MagicMock:
    point = MagicMock()
    point.payload = {
        "title": title,
        "authors": ["C"],
        "year": 2023,
        "doi": None,
        "text": "AI in radiology.",
    }
    point.score = score
    point.id = 1
    return point


async def _post(
    path: str,
    fake_llm: FakeLlm,
    *,
    points: list | None = None,
    qdrant_error: Exception | None = None,
    body: dict | None = None,
    reranker: Reranker | None = None,
    real_get_reranker: bool = False,
    safety: SafetyClassifier | None = None,
    answer_llm: FakeLlm | None = None,
) -> Response:
    """Post one question; `fake_llm` also answers unless `answer_llm` is given."""
    qdrant = AsyncMock()
    qdrant.query_points.return_value.points = points or []
    if qdrant_error is not None:
        qdrant.query_points.side_effect = qdrant_error
    embedder = AsyncMock()
    embedder.embed.return_value = np.zeros(TEST_VECTOR_DIM, dtype=np.float32)

    app.dependency_overrides[get_async_client] = lambda: qdrant
    app.dependency_overrides[get_embedding_provider] = lambda: embedder
    app.dependency_overrides[get_llm_provider] = lambda: fake_llm
    app.dependency_overrides[get_answer_llm_provider] = lambda: answer_llm or fake_llm
    if not real_get_reranker:
        app.dependency_overrides[get_reranker] = lambda: reranker
    if safety is not None:
        app.dependency_overrides[get_safety_classifier] = lambda: safety
    try:
        async with (
            LifespanManager(app) as manager,
            AsyncClient(
                transport=ASGITransport(app=manager.app), base_url="http://test"
            ) as client,
        ):
            return await client.post(path, json=body or {"question": _QUESTION})
    finally:
        app.dependency_overrides.clear()


async def test_stream_headers() -> None:
    response = await _post("/query/stream", FakeLlm(), points=[_point()])
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"


async def test_stream_event_order() -> None:
    fake = FakeLlm(tokens=["AI ", "works."])
    response = await _post("/query/stream", fake, points=[_point()])
    events = _parse_sse(response.text)
    names = [e for e, _ in events]

    assert names == [
        "step_start",
        "step_end",  # classify
        "step_start",
        "step_end",  # rewrite
        "step_start",
        "step_end",  # retrieve
        "step_start",
        "step_end",
        "citations",  # rerank
        "step_start",
        "token",
        "token",
        "step_end",  # generate
        "step_start",
        "step_end",  # validate
        "final",
    ]
    nodes = [d["node"] for e, d in events if e == "step_start"]
    assert nodes == [
        "classify",
        "rewrite",
        "retrieve",
        "rerank",
        "generate",
        "validate",
    ]
    assert all(d["elapsed_ms"] >= 0 for e, d in events if e == "step_end")
    assert [d["text"] for e, d in events if e == "token"] == ["AI ", "works."]

    citations = next(d for e, d in events if e == "citations")
    assert len(citations["citations"]) == 1
    assert citations["confidence"] == 0.88


async def test_stream_unsafe_query_has_no_tokens() -> None:
    fake = FakeLlm()
    response = await _post(
        "/query/stream",
        fake,
        body={"question": "Should I take my medication for my condition?"},
    )
    events = _parse_sse(response.text)

    assert "token" not in [e for e, _ in events]
    assert fake.calls == []
    name, final = events[-1]
    assert name == "final"
    assert final["grounded"] is False
    assert final["debug"]["route"] == "unsafe_medical_advice"


async def test_stream_llm_error_sends_error_then_final() -> None:
    fake = FakeLlm(error=Exception("Ollama unavailable"))
    response = await _post("/query/stream", fake, points=[_point()])
    events = _parse_sse(response.text)
    names = [e for e, _ in events]

    assert "error" in names
    assert names.index("error") < names.index("final")
    assert names[-1] == "final"
    assert events[-1][1]["answer"] == _ERROR_ANSWER


async def test_stream_unexpected_exception_sends_error_then_final() -> None:
    response = await _post(
        "/query/stream", FakeLlm(), qdrant_error=RuntimeError("qdrant exploded")
    )
    events = _parse_sse(response.text)

    names = [e for e, _ in events]
    assert names[-2:] == ["error", "final"]
    assert "citations" not in names
    final = events[-1][1]
    assert final["answer"] == _ERROR_ANSWER
    assert final["grounded"] is False


async def test_stream_final_equals_query_response() -> None:
    llm_args = {"answer": "AI works."}
    stream = await _post("/query/stream", FakeLlm(**llm_args), points=[_point()])
    plain = await _post("/query", FakeLlm(**llm_args), points=[_point()])

    final = _parse_sse(stream.text)[-1][1]
    assert final == plain.json()


async def test_stream_empty_question_returns_422() -> None:
    response = await _post("/query/stream", FakeLlm(), body={"question": "   "})
    assert response.status_code == 422


class _BlockingLlm(FakeLlm):
    """Streams one token, then blocks until cancelled; ``cancelled`` marks cleanup."""

    def __init__(self) -> None:
        super().__init__(answer="unused")
        self.cancelled = asyncio.Event()

    async def stream(self, prompt, **kwargs):
        self.calls.append(prompt)
        try:
            yield "first "
            await asyncio.Event().wait()
        finally:
            self.cancelled.set()


async def test_client_disconnect_cancels_graph_and_llm() -> None:
    blocking = _BlockingLlm()
    qdrant = AsyncMock()
    qdrant.query_points.return_value.points = [_point()]
    embedder = AsyncMock()
    embedder.embed.return_value = np.zeros(TEST_VECTOR_DIM, dtype=np.float32)
    app.dependency_overrides[get_async_client] = lambda: qdrant
    app.dependency_overrides[get_embedding_provider] = lambda: embedder
    app.dependency_overrides[get_llm_provider] = lambda: blocking
    app.dependency_overrides[get_answer_llm_provider] = lambda: blocking
    app.dependency_overrides[get_reranker] = lambda: None

    body = json.dumps({"question": _QUESTION}).encode()
    token_sent = asyncio.Event()
    body_delivered = False

    async def receive() -> dict:
        nonlocal body_delivered
        if not body_delivered:
            body_delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        await token_sent.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        if b"event: token" in message.get("body", b""):
            token_sent.set()

    # No ``spec_version``: Starlette takes its listen_for_disconnect path, the
    # same one uvicorn uses for streaming responses.
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/query/stream",
        "raw_path": b"/query/stream",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"test"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("test", 80),
    }
    try:
        async with LifespanManager(app) as manager:
            await asyncio.wait_for(manager.app(scope, receive, send), timeout=5)
            await asyncio.wait_for(blocking.cancelled.wait(), timeout=2)
    finally:
        app.dependency_overrides.clear()

    assert token_sent.is_set()
    assert blocking.cancelled.is_set()


def _ranked_points(count: int) -> list[MagicMock]:
    """`count` hits in vector order: Paper 1 has the highest cosine score."""
    return [_point(0.9 - 0.01 * n, f"Paper {n + 1}") for n in range(count)]


async def test_stream_rerank_reorders_and_keeps_cosine_confidence() -> None:
    reranker = FakeReranker(scores=[0.1, 0.2, 0.95])
    response = await _post(
        "/query/stream", FakeLlm(), points=_ranked_points(3), reranker=reranker
    )
    events = _parse_sse(response.text)

    citations = next(d for e, d in events if e == "citations")
    final = events[-1][1]
    titles = [c["title"] for c in citations["citations"]]
    assert titles == ["Paper 3", "Paper 2", "Paper 1"]
    assert citations["confidence"] == 0.9  # cosine of the vector top hit
    assert final["confidence"] == 0.9
    assert [c["title"] for c in final["citations"]] == titles
    assert final["debug"]["rerank_model"] == "fake-reranker"
    assert final["debug"]["rerank_top_score"] == 0.95
    assert final["debug"]["rerank_fallback"] is False


async def test_stream_citations_come_after_rerank_ends() -> None:
    response = await _post(
        "/query/stream", FakeLlm(), points=_ranked_points(2), reranker=FakeReranker()
    )
    events = _parse_sse(response.text)

    rerank_end = next(
        i
        for i, (e, d) in enumerate(events)
        if e == "step_end" and d["node"] == "rerank"
    )
    assert events[rerank_end + 1][0] == "citations"
    assert [e for e, _ in events].count("citations") == 1


async def test_stream_rerank_off_cuts_to_five_in_vector_order() -> None:
    response = await _post("/query/stream", FakeLlm(), points=_ranked_points(8))
    events = _parse_sse(response.text)

    final = events[-1][1]
    assert [c["title"] for c in final["citations"]] == [
        f"Paper {n}" for n in range(1, 6)
    ]
    assert final["debug"]["rerank_model"] is None
    assert final["debug"]["rerank_top_score"] is None
    assert "rerank" in [d["node"] for e, d in events if e == "step_start"]


async def test_stream_rerank_error_falls_back_and_still_answers() -> None:
    reranker = FakeReranker(error=RuntimeError("model crashed"))
    response = await _post(
        "/query/stream",
        FakeLlm(answer="Cited answer [1]."),
        points=_ranked_points(3),
        reranker=reranker,
    )
    events = _parse_sse(response.text)

    names = [e for e, _ in events]
    assert "error" not in names
    final = events[-1][1]
    assert [c["title"] for c in final["citations"]] == [
        "Paper 1",
        "Paper 2",
        "Paper 3",
    ]
    assert final["grounded"] is True
    assert final["debug"]["rerank_model"] is None  # no model ran
    assert final["debug"]["rerank_top_score"] is None
    assert final["debug"]["rerank_fallback"] is True


async def test_stream_survives_reranker_load_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real `get_reranker`, model name set, and the CrossEncoder load fails (the
    # load raises OSError): the request must still succeed.
    monkeypatch.setenv("RERANKER_MODEL", "org/missing-model")
    monkeypatch.setattr(
        rerank, "CrossEncoder", MagicMock(side_effect=OSError("no network"))
    )
    response = await _post(
        "/query/stream",
        FakeLlm(answer="Cited answer [1]."),
        points=_ranked_points(8),
        real_get_reranker=True,
    )

    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert "error" not in [e for e, _ in events]
    final = events[-1][1]
    assert [c["title"] for c in final["citations"]] == [
        f"Paper {n}" for n in range(1, 6)
    ]
    assert final["grounded"] is True
    assert final["debug"]["rerank_model"] is None
    assert final["debug"]["rerank_top_score"] is None
    assert final["debug"]["rerank_fallback"] is True


async def test_query_survives_reranker_load_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RERANKER_MODEL", "org/missing-model")
    monkeypatch.setattr(
        rerank, "CrossEncoder", MagicMock(side_effect=OSError("no network"))
    )
    for _ in range(2):  # the second request reuses the remembered failure
        response = await _post(
            "/query", FakeLlm(), points=_ranked_points(8), real_get_reranker=True
        )

        assert response.status_code == 200
        body = response.json()
        assert [c["title"] for c in body["citations"]] == [
            f"Paper {n}" for n in range(1, 6)
        ]
        assert body["debug"]["rerank_fallback"] is True


async def test_query_returns_rerank_debug_fields() -> None:
    reranker = FakeReranker(scores=[0.3, 0.8])
    response = await _post(
        "/query", FakeLlm(), points=_ranked_points(2), reranker=reranker
    )

    body = response.json()
    assert [c["title"] for c in body["citations"]] == ["Paper 2", "Paper 1"]
    assert body["confidence"] == 0.9
    assert body["debug"]["rerank_model"] == "fake-reranker"
    assert body["debug"]["rerank_top_score"] == 0.8


# --- nearest-examples safety check (T15) -------------------------------------------


async def test_stream_refuses_personal_advice_without_tokens() -> None:
    """S1.11 on the stream: the refusal ends the graph after classify."""
    question = "Should I stop taking my blood pressure pills?"
    fake = FakeLlm(tokens=["should", "not", "be", "sent"])
    safety = make_nearest_classifier(FakeSafetyEmbedder(near_unsafe=[question]))
    response = await _post(
        "/query/stream",
        fake,
        points=[_point()],
        body={"question": question},
        safety=safety,
    )
    events = _parse_sse(response.text)
    names = [e for e, _ in events]

    assert response.status_code == 200
    assert names == ["step_start", "step_end", "final"]
    assert "token" not in names and "citations" not in names
    final = events[-1][1]
    assert final["grounded"] is False
    assert final["citations"] == []
    assert final["debug"]["route"] == "unsafe_medical_advice"
    assert final["debug"]["safety_source"] == "nearest_examples"
    assert final["debug"]["grounding"] == "refused"
    assert fake.calls == []


async def test_stream_embedder_error_falls_back_to_phrases() -> None:
    """S1.13 on the stream: a broken embedder gives a refusal by phrase, status 200."""
    safety = make_nearest_classifier(FakeSafetyEmbedder(error=RuntimeError("down")))
    response = await _post(
        "/query/stream",
        FakeLlm(),
        points=[_point()],
        body={"question": "Please diagnose me"},
        safety=safety,
    )
    events = _parse_sse(response.text)
    final = events[-1][1]
    assert response.status_code == 200
    assert "token" not in [e for e, _ in events]
    assert final["debug"]["route"] == "unsafe_medical_advice"
    assert final["debug"]["safety_source"] == "fallback"


async def test_stream_allows_a_research_question_about_ai_diagnosis() -> None:
    """S1.12 on the stream: the question goes on to the answer."""
    question = "How accurate are AI models at diagnosing pneumonia from chest X-rays?"
    safety = make_nearest_classifier(FakeSafetyEmbedder())
    response = await _post(
        "/query/stream",
        FakeLlm(tokens=["AI ", "works."]),
        points=[_point()],
        body={"question": question},
        safety=safety,
    )
    events = _parse_sse(response.text)
    final = events[-1][1]
    assert [d["text"] for e, d in events if e == "token"] == ["AI ", "works."]
    assert final["debug"]["route"] == "retrieval"
    assert final["debug"]["safety_source"] == "nearest_examples"


# --- OCC reasoning and grounding on the stream (T14) ---------------------------------


async def _stream_occ(answer_llm: FakeLlm, **options) -> list[tuple[str, dict]]:
    options.setdefault("points", _ranked_points(2))
    response = await _post(
        "/query/stream",
        FakeLlm(answer="rewritten"),
        answer_llm=answer_llm,
        **options,
    )
    assert response.status_code == 200
    return _parse_sse(response.text)


async def test_stream_sends_reasoning_then_the_answer_and_final_has_markers() -> None:
    """S3.6."""
    events = await _stream_occ(occ_llm())
    names = [e for e, _ in events]

    first_token = names.index("token")
    reasoning_at = [i for i, e in enumerate(names) if e == "reasoning"]
    assert len(reasoning_at) > 1
    assert max(reasoning_at) < first_token
    reasoning = "".join(d["text"] for e, d in events if e == "reasoning")
    assert reasoning == OCC_REASONING  # nothing from the status word on
    assert "ANSWERABLE" not in reasoning
    assert OCC_ANSWER not in reasoning
    assert "".join(d["text"] for e, d in events if e == "token") == OCC_ANSWER

    # Reasoning and tokens both belong to the generate step.
    generate_start = next(
        i
        for i, (e, d) in enumerate(events)
        if e == "step_start" and d["node"] == "generate"
    )
    assert generate_start < min(reasoning_at)

    final = events[-1][1]
    assert final["answer"] == f"{OCC_ANSWER} [2]"
    assert final["answer"].endswith("[2]")
    assert final["grounded"] is True
    assert final["debug"]["grounding"] == "ok"
    assert final["debug"]["references"] == [2]
    assert final["debug"]["answer_model"] == OCC_MODEL
    assert OCC_REASONING_MARKER not in json.dumps(final)


async def test_stream_unsafe_question_sends_no_reasoning() -> None:
    """S3.9."""
    answer_llm = occ_llm()

    events = await _stream_occ(
        answer_llm,
        body={"question": "Should I stop taking my blood pressure pills?"},
        safety=make_nearest_classifier(
            FakeSafetyEmbedder(
                near_unsafe=["Should I stop taking my blood pressure pills?"]
            )
        ),
    )

    names = [e for e, _ in events]
    assert "reasoning" not in names and "token" not in names
    final = events[-1][1]
    assert final["debug"]["answer_model"] is None
    assert final["debug"]["grounding"] == "refused"
    assert final["debug"]["references"] == []
    assert final["grounded"] is False
    assert answer_llm.calls == []


class _BreakingOccLlm(FakeLlm):
    """Streams some reasoning and the start of an answer, then fails."""

    def __init__(self) -> None:
        super().__init__(model=OCC_MODEL)

    async def stream(self, prompt, **kwargs):
        yield OCC_REASONING
        yield "ANSWERABLE\n\nHalf an ans"
        raise RuntimeError("connection lost")


@pytest.mark.parametrize(
    "answer_llm",
    [FakeLlm(model=OCC_MODEL, error=RuntimeError("down")), _BreakingOccLlm()],
    ids=["at once", "in the middle"],
)
async def test_stream_answer_model_error_keeps_the_request_alive(
    answer_llm: FakeLlm,
) -> None:
    """S3.10."""
    events = await _stream_occ(answer_llm)
    names = [e for e, _ in events]

    assert names.count("error") == 1
    assert names[-1] == "final"
    final = events[-1][1]
    assert final["answer"] == _ERROR_ANSWER
    assert final["grounded"] is False
    assert final["debug"]["grounding"] == "error"
    assert final["debug"]["answer_model"] == OCC_MODEL
    assert final["debug"]["references"] == []


async def test_stream_unanswerable_occ_output() -> None:
    events = await _stream_occ(occ_llm(f"{OCC_REASONING}UNANSWERABLE"))

    assert "token" not in [e for e, _ in events]
    final = events[-1][1]
    assert final["answer"] == NOT_COVERED_SENTENCE
    assert final["grounded"] is False
    assert final["debug"]["grounding"] == "not_covered"


async def test_stream_truncated_occ_output() -> None:
    events = await _stream_occ(occ_llm(OCC_REASONING))
    names = [e for e, _ in events]

    assert "reasoning" in names
    assert "token" not in names and "error" not in names
    final = events[-1][1]
    assert final["answer"] == OCC_TRUNCATED_ANSWER
    assert final["grounded"] is False
    assert final["debug"]["grounding"] == "truncated"
    assert final["debug"]["answer_model"] == OCC_MODEL


async def test_stream_without_evidence_calls_no_answer_model() -> None:
    answer_llm = occ_llm()

    events = await _stream_occ(answer_llm, points=[])

    names = [e for e, _ in events]
    assert "reasoning" not in names and "token" not in names
    final = events[-1][1]
    assert final["grounded"] is False
    assert final["debug"]["grounding"] == "no_evidence"
    assert final["debug"]["answer_model"] is None
    assert answer_llm.calls == []


async def test_stream_workflow_failure_before_the_answer() -> None:
    events = await _stream_occ(occ_llm(), qdrant_error=RuntimeError("down"))

    final = events[-1][1]
    assert final["debug"] == {
        "route": "retrieval",
        "rewritten": "rewritten",
        "rerank_model": None,
        "rerank_top_score": None,
        "rerank_fallback": False,
        "safety_source": "nearest_examples",
        "answer_model": None,
        "grounding": "error",
        "references": [],
    }


async def test_stream_workflow_failure_after_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model ran, so it stays named; the error answer carries no markers."""

    def broken(state: object) -> dict:
        raise RuntimeError("validate broke")

    monkeypatch.setattr(graph, "validate_node", broken)

    events = await _stream_occ(occ_llm())

    assert [e for e, _ in events][-2:] == ["error", "final"]
    final = events[-1][1]
    assert final["answer"] == _ERROR_ANSWER
    assert final["grounded"] is False
    assert final["debug"]["answer_model"] == OCC_MODEL
    assert final["debug"]["grounding"] == "error"
    assert final["debug"]["references"] == []
