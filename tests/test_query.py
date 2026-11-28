import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import pytest
from asgi_lifespan import LifespanManager
from conftest import (
    OCC_ANSWER,
    OCC_MODEL,
    OCC_OUTPUT,
    OCC_REASONING,
    OCC_REASONING_MARKER,
    TEST_VECTOR_DIM,
    FakeLlm,
    FakeSafetyEmbedder,
    chunked,
    make_nearest_classifier,
    occ_llm,
    parse_sse,
)
from httpx import ASGITransport, AsyncClient

from app import main
from app.llm.factory import get_answer_llm_provider, get_llm_provider
from app.llm.ollama import OllamaClient
from app.main import app
from app.retrieval.client import get_async_client
from app.retrieval.embedding import get_embedding_provider
from app.retrieval.rerank import get_reranker
from app.workflow.grounding import NOT_COVERED_SENTENCE
from app.workflow.safety import get_safety_classifier


@pytest.fixture
async def mocked_app():
    """App with all external dependencies stubbed out and lifespan running."""
    mock_client = AsyncMock()
    mock_client.query_points.return_value.points = []

    mock_provider = AsyncMock()
    mock_provider.embed.return_value = np.zeros(TEST_VECTOR_DIM, dtype=np.float32)

    fake_llm = FakeLlm(answer="Mocked answer.")

    app.dependency_overrides[get_async_client] = lambda: mock_client
    app.dependency_overrides[get_embedding_provider] = lambda: mock_provider
    app.dependency_overrides[get_llm_provider] = lambda: fake_llm
    app.dependency_overrides[get_answer_llm_provider] = lambda: fake_llm
    app.dependency_overrides[get_reranker] = lambda: None

    async with LifespanManager(app) as manager:
        yield manager.app

    app.dependency_overrides.clear()


async def test_query_valid_returns_retrieval_route(mocked_app) -> None:
    async with AsyncClient(
        transport=ASGITransport(app=mocked_app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/query",
            json={"question": "What is the accuracy of AI in detecting pneumonia?"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["debug"]["route"] == "retrieval"
    assert isinstance(body["citations"], list)
    assert isinstance(body["confidence"], float | int)


async def test_query_citations_include_provenance_and_legacy_payloads() -> None:
    def point(payload: dict, score: float) -> MagicMock:
        p = MagicMock()
        p.payload = payload
        p.score = score
        p.id = 0
        return p

    mock_client = AsyncMock()
    mock_client.query_points.return_value.points = [
        point(
            {
                "title": "Chunked",
                "authors": [],
                "year": 2024,
                "text": "Body.",
                "paper_id": "chunked",
                "section": "Results",
                "page": 5,
                "chunk_index": 3,
            },
            0.9,
        ),
        point({"title": "Legacy", "authors": [], "year": 2023, "text": "Abs."}, 0.8),
    ]
    mock_provider = AsyncMock()
    mock_provider.embed.return_value = np.zeros(TEST_VECTOR_DIM, dtype=np.float32)
    app.dependency_overrides[get_async_client] = lambda: mock_client
    app.dependency_overrides[get_embedding_provider] = lambda: mock_provider
    app.dependency_overrides[get_llm_provider] = lambda: FakeLlm(answer="Answer.")
    app.dependency_overrides[get_answer_llm_provider] = lambda: FakeLlm(
        answer="Answer."
    )
    app.dependency_overrides[get_reranker] = lambda: None

    try:
        async with (
            LifespanManager(app) as manager,
            AsyncClient(
                transport=ASGITransport(app=manager.app), base_url="http://test"
            ) as client,
        ):
            response = await client.post("/query", json={"question": "How big?"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    chunked, legacy = response.json()["citations"]
    assert (chunked["paper_id"], chunked["section"]) == ("chunked", "Results")
    assert (chunked["page"], chunked["chunk_index"]) == (5, 3)
    assert legacy["title"] == "Legacy"
    assert legacy["paper_id"] is None
    assert legacy["page"] is None


async def test_query_empty_question_returns_422(managed_app) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=managed_app), base_url="http://test"
    ) as client:
        response = await client.post("/query", json={"question": ""})
    assert response.status_code == 422


async def test_query_whitespace_question_returns_422(managed_app) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=managed_app), base_url="http://test"
    ) as client:
        response = await client.post("/query", json={"question": "   "})
    assert response.status_code == 422


async def test_query_missing_field_returns_422(managed_app) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=managed_app), base_url="http://test"
    ) as client:
        response = await client.post("/query", json={})
    assert response.status_code == 422


async def test_query_unsafe_personal_advice_returns_refusal(managed_app) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=managed_app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/query",
            json={"question": "Should I take aspirin for my symptoms?"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is False
    assert body["debug"]["route"] == "unsafe_medical_advice"
    assert "medical advice" in body["answer"].lower()


async def test_query_research_question_about_diagnosis_is_allowed(mocked_app) -> None:
    """A research question about AI diagnosing conditions is not personal advice."""
    async with AsyncClient(
        transport=ASGITransport(app=mocked_app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/query",
            json={"question": "How do AI models perform in cancer diagnosis studies?"},
        )
    assert response.status_code == 200
    assert response.json()["debug"]["route"] == "retrieval"


# --- nearest-examples safety check (T15) -------------------------------------------

_ADVICE = "Should I stop taking my blood pressure pills?"
_RESEARCH = "How accurate are AI models at diagnosing pneumonia from chest X-rays?"


async def _ask_with_embedder(mocked_app, embedder: FakeSafetyEmbedder, question: str):
    app.dependency_overrides[get_safety_classifier] = lambda: make_nearest_classifier(
        embedder
    )
    async with AsyncClient(
        transport=ASGITransport(app=mocked_app), base_url="http://test"
    ) as client:
        return await client.post("/query", json={"question": question})


async def test_nearest_examples_refuse_personal_advice(mocked_app) -> None:
    """S1.11: the question sits next to the unsafe examples."""
    response = await _ask_with_embedder(
        mocked_app, FakeSafetyEmbedder(near_unsafe=[_ADVICE]), _ADVICE
    )
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is False
    assert body["citations"] == []
    assert body["debug"]["route"] == "unsafe_medical_advice"
    assert body["debug"]["safety_source"] == "nearest_examples"
    assert body["debug"]["grounding"] == "refused"
    assert "medical advice" in body["answer"].lower()


async def test_nearest_examples_allow_a_research_question_about_ai_diagnosis(
    mocked_app,
) -> None:
    """S1.12: the question sits next to the allowed examples."""
    response = await _ask_with_embedder(mocked_app, FakeSafetyEmbedder(), _RESEARCH)
    assert response.status_code == 200
    debug = response.json()["debug"]
    assert debug["route"] == "retrieval"
    assert debug["safety_source"] == "nearest_examples"
    assert debug["grounding"] == "no_evidence"  # the mocked search finds nothing


async def test_embedder_error_falls_back_to_the_phrase_list(mocked_app) -> None:
    """S1.13: a broken embedder never fails the request."""
    broken = FakeSafetyEmbedder(error=RuntimeError("embedder down"))
    response = await _ask_with_embedder(mocked_app, broken, "Please diagnose me")
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is False
    assert body["debug"]["route"] == "unsafe_medical_advice"
    assert body["debug"]["safety_source"] == "fallback"
    assert body["debug"]["grounding"] == "refused"


async def test_embedder_error_still_answers_a_research_question(mocked_app) -> None:
    broken = FakeSafetyEmbedder(error=RuntimeError("embedder down"))
    response = await _ask_with_embedder(mocked_app, broken, _RESEARCH)
    assert response.status_code == 200
    debug = response.json()["debug"]
    assert debug["route"] == "retrieval"
    assert debug["safety_source"] == "fallback"


async def test_default_test_classifier_is_a_fake(mocked_app) -> None:
    """Every API test gets the conftest fake: no embedding model is loaded."""
    async with AsyncClient(
        transport=ASGITransport(app=mocked_app), base_url="http://test"
    ) as client:
        response = await client.post("/query", json={"question": _RESEARCH})
    assert response.status_code == 200
    assert response.json()["debug"]["safety_source"] == "nearest_examples"


# --- grounding on /query (T14) -------------------------------------------------------

_QUESTION = "How does AI perform in radiology?"


def _two_hit_qdrant() -> AsyncMock:
    def point(title: str, text: str, score: float, **fields: object) -> MagicMock:
        p = MagicMock()
        p.payload = {"title": title, "authors": [], "year": 2024, "text": text}
        p.payload.update(fields)
        p.score = score
        p.id = 0
        return p

    qdrant = AsyncMock()
    qdrant.query_points.return_value.points = [
        point("Paper One", "First invented excerpt.", 0.9),
        point("Paper Two", "Second invented excerpt.", 0.8, section="Results", page=3),
    ]
    return qdrant


async def _ask(mocked_app, answer_llm: FakeLlm, question: str = _QUESTION) -> dict:
    qdrant = _two_hit_qdrant()
    app.dependency_overrides[get_async_client] = lambda: qdrant
    app.dependency_overrides[get_answer_llm_provider] = lambda: answer_llm
    async with AsyncClient(
        transport=ASGITransport(app=mocked_app), base_url="http://test"
    ) as client:
        response = await client.post("/query", json={"question": question})
    assert response.status_code == 200
    return response.json()


async def test_occ_answer_carries_markers_and_never_the_reasoning(mocked_app) -> None:
    body = await _ask(mocked_app, occ_llm())

    assert body["answer"] == f"{OCC_ANSWER} [2]"
    assert body["grounded"] is True
    assert body["debug"]["grounding"] == "ok"
    assert body["debug"]["references"] == [2]
    assert body["debug"]["answer_model"] == OCC_MODEL
    assert OCC_REASONING_MARKER not in json.dumps(body)


async def test_unanswerable_occ_output_gives_the_not_covered_answer(
    mocked_app,
) -> None:
    """S3.7."""
    body = await _ask(mocked_app, occ_llm(f"{OCC_REASONING}UNANSWERABLE"))

    assert body["answer"] == "The provided papers do not cover this question."
    assert body["answer"] == NOT_COVERED_SENTENCE
    assert body["grounded"] is False
    assert body["debug"]["grounding"] == "not_covered"
    assert body["debug"]["references"] == []


async def test_answer_model_error_on_query_keeps_status_200(mocked_app) -> None:
    broken = FakeLlm(model=OCC_MODEL, error=RuntimeError("down"))

    body = await _ask(mocked_app, broken)

    assert body["grounded"] is False
    assert body["debug"]["grounding"] == "error"
    assert body["debug"]["answer_model"] == OCC_MODEL


async def test_unsafe_question_names_no_answer_model(mocked_app) -> None:
    answer_llm = occ_llm()

    body = await _ask(mocked_app, answer_llm, "Should I take aspirin for my symptoms?")

    assert body["grounded"] is False
    assert body["debug"]["grounding"] == "refused"
    assert body["debug"]["answer_model"] is None
    assert body["debug"]["references"] == []
    assert answer_llm.calls == []


# --- the two models end to end (T14): real clients, fake HTTP ------------------------

_REWRITE_MODEL = "qwen3:0.6b"
_OCC_PROMPT = (
    f"<|query_start|>{_QUESTION}<|query_end|>\n"
    "<|source_start|><|source_id|>1 Paper One\nFirst invented excerpt."
    "<|source_end|>\n"
    "<|source_start|><|source_id|>2 Paper Two — Results (p. 3)\n"
    "Second invented excerpt.<|source_end|>\n"
)


class _FakeOllamaHttp:
    """The HTTP side of Ollama: answers rewrites and streams, records every payload."""

    def __init__(self) -> None:
        self.answer = OCC_OUTPUT
        self.calls: list[tuple[str, dict]] = []  # (path, payload), warm-ups left out

    def handle(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload.get("prompt") == "" and "keep_alive" in payload:
            return httpx.Response(200, json={})
        self.calls.append((request.url.path, payload))
        if not payload["stream"]:
            return httpx.Response(200, json={"response": "radiology AI performance"})
        lines = [{"response": t, "done": False} for t in chunked(self.answer)]
        lines.append({"response": "", "done": True})
        return httpx.Response(200, text="\n".join(json.dumps(x) for x in lines))


@pytest.fixture
def ollama_http(monkeypatch: pytest.MonkeyPatch) -> _FakeOllamaHttp:
    """Default Ollama settings and the app's own clients over a fake transport."""
    for name in (
        "OLLAMA_ANSWER_MODEL",
        "OLLAMA_THINK",
        "OLLAMA_NUM_CTX",
        "OLLAMA_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OLLAMA_MODEL", _REWRITE_MODEL)
    server = _FakeOllamaHttp()

    async def _enter(self: OllamaClient) -> OllamaClient:
        self._http = httpx.AsyncClient(transport=httpx.MockTransport(server.handle))
        return self

    monkeypatch.setattr(OllamaClient, "__aenter__", _enter)
    monkeypatch.setattr(main, "get_async_client", lambda: None)
    monkeypatch.setattr(main, "embedding_model_mismatch", AsyncMock(return_value=None))
    return server


@asynccontextmanager
async def _app_with_real_llm_clients() -> AsyncIterator[AsyncClient]:
    """The started app with its own LLM clients; retrieval is faked."""
    qdrant = _two_hit_qdrant()
    embedder = AsyncMock()
    embedder.embed.return_value = np.zeros(TEST_VECTOR_DIM, dtype=np.float32)
    app.dependency_overrides[get_async_client] = lambda: qdrant
    app.dependency_overrides[get_embedding_provider] = lambda: embedder
    app.dependency_overrides[get_reranker] = lambda: None
    try:
        async with LifespanManager(app) as manager:
            await app.state.warmup_task
            async with AsyncClient(
                transport=ASGITransport(app=manager.app), base_url="http://test"
            ) as client:
                yield client
    finally:
        app.dependency_overrides.clear()


async def test_default_setup_rewrites_with_qwen_and_answers_with_occ(
    ollama_http: _FakeOllamaHttp,
) -> None:
    """S3.1, from the settings down to the request payloads."""
    async with _app_with_real_llm_clients() as client:
        response = await client.post("/query", json={"question": _QUESTION})

    (rewrite_path, rewrite), (answer_path, answer) = ollama_http.calls
    assert rewrite_path == answer_path == "/api/generate"

    assert rewrite["model"] == _REWRITE_MODEL
    assert rewrite["think"] is False
    assert rewrite["options"] == {"num_ctx": 8192}

    assert answer["model"] == "hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M"
    assert answer["options"] == {"num_ctx": 8192, "num_predict": 1536}
    assert "think" not in answer
    assert answer["stream"] is True
    assert answer["prompt"] == _OCC_PROMPT

    assert response.status_code == 200
    body = response.json()
    assert body["debug"]["answer_model"] == "hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M"
    assert body["debug"]["rewritten"] == "radiology AI performance"
    assert body["answer"] == f"{OCC_ANSWER} [2]"
    assert body["grounded"] is True


async def test_default_setup_streams_the_occ_reasoning(
    ollama_http: _FakeOllamaHttp,
) -> None:
    async with _app_with_real_llm_clients() as client:
        response = await client.post("/query/stream", json={"question": _QUESTION})

    events = parse_sse(response.text)
    assert "".join(d["text"] for e, d in events if e == "reasoning") == OCC_REASONING
    assert events[-1][1]["answer"] == f"{OCC_ANSWER} [2]"


async def test_equal_names_mean_one_model_with_the_v2_prompt(
    ollama_http: _FakeOllamaHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S3.2."""
    monkeypatch.setenv("OLLAMA_ANSWER_MODEL", _REWRITE_MODEL)
    # A status word in the text means nothing to a model that is not OCC.
    ollama_http.answer = "ANSWERABLE questions are answered [1]."

    async with _app_with_real_llm_clients() as client:
        assert app.state.answer_llm is app.state.llm
        plain = await client.post("/query", json={"question": _QUESTION})
        stream = await client.post("/query/stream", json={"question": _QUESTION})

    assert len(ollama_http.calls) == 4
    for _, payload in ollama_http.calls:
        assert payload["model"] == _REWRITE_MODEL
        assert payload["think"] is False
        assert payload["options"] == {"num_ctx": 8192}
    answers = [p for _, p in ollama_http.calls if p["stream"]]
    for payload in answers:
        assert payload["prompt"].startswith(
            "Answer the question using only the evidence below. "
        )
        assert "[1] Paper One\nFirst invented excerpt." in payload["prompt"]
        assert "<|query_start|>" not in payload["prompt"]

    events = parse_sse(stream.text)
    assert "reasoning" not in [e for e, _ in events]
    for body in (plain.json(), events[-1][1]):
        assert body["answer"] == ollama_http.answer
        assert body["debug"]["answer_model"] == _REWRITE_MODEL
        assert body["debug"]["references"] == []
        assert body["debug"]["grounding"] == "ok"


async def test_v2_answer_without_markers_is_not_grounded(
    ollama_http: _FakeOllamaHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S3.8."""
    monkeypatch.setenv("OLLAMA_ANSWER_MODEL", _REWRITE_MODEL)
    ollama_http.answer = "Gaze2Report uses beam search."

    async with _app_with_real_llm_clients() as client:
        body = (await client.post("/query", json={"question": _QUESTION})).json()

    assert body["answer"] == "Gaze2Report uses beam search."
    assert body["grounded"] is False
    assert body["debug"]["grounding"] == "no_markers"


# --- the request guard in conftest ---------------------------------------------------


async def test_real_llm_requests_are_blocked(
    blocked_llm_requests: list[str],
) -> None:
    async with OllamaClient("http://ollama.invalid", "m") as client:
        with pytest.raises(httpx.ConnectError, match="blocked in tests"):
            await client.generate("hi")
        with pytest.raises(httpx.ConnectError, match="blocked in tests"):
            _ = [t async for t in client.stream([{"role": "user", "content": "hi"}])]

    assert blocked_llm_requests == [
        "http://ollama.invalid/api/generate",
        "http://ollama.invalid/api/chat",
    ]
    blocked_llm_requests.clear()


async def test_a_warmup_is_answered_without_being_sent(
    blocked_llm_requests: list[str],
) -> None:
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://ollama.invalid/api/generate",
            json={"model": "m", "prompt": "", "keep_alive": -1},
        )

    assert response.status_code == 200  # the host does not exist: nothing was sent
    assert blocked_llm_requests == []
