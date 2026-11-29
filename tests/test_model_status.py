import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from app import main
from app.llm.factory import get_answer_llm_provider, get_llm_provider
from app.llm.gemini import GeminiClient
from app.llm.ollama import OllamaClient
from app.main import app

REWRITE_MODEL = "qwen3:0.6b"
ANSWER_MODEL = "hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M"
CONTRACT_PATH = Path(__file__).parents[1] / "contracts" / "query-stream-events.json"


def _make_mock_ollama(warm: bool, model: str = "qwen3.5:4b") -> AsyncMock:
    mock = AsyncMock()
    mock.is_model_warm.return_value = warm
    mock.model = model
    return mock


def _override_both(warm: bool) -> None:
    llm = _make_mock_ollama(warm=warm)
    answer = _make_mock_ollama(warm=warm, model="answer-model")
    app.dependency_overrides[get_llm_provider] = lambda: llm
    app.dependency_overrides[get_answer_llm_provider] = lambda: answer


class FakeOllamaServer:
    """In-memory Ollama behind both clients: records loads, reports `warm` models."""

    def __init__(self) -> None:
        self.warm: set[str] = set()
        self.refuse: set[str] = set()  # models whose load request fails to connect
        self.loads: list[dict] = []
        self.ps_calls = 0
        self.opened: list[OllamaClient] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            self.ps_calls += 1
            return httpx.Response(
                200, json={"models": [{"name": name} for name in sorted(self.warm)]}
            )
        payload = json.loads(request.content)
        if payload["model"] in self.refuse:
            raise httpx.ConnectError("refused", request=request)
        self.loads.append(payload)
        return httpx.Response(200, json={})


@pytest.fixture
def ollama_server(monkeypatch: pytest.MonkeyPatch) -> FakeOllamaServer:
    """The real app clients, talking to a fake Ollama; no Qdrant, no network."""
    for name in (
        "LLM_PROVIDER",
        "OLLAMA_MODEL",
        "OLLAMA_ANSWER_MODEL",
        "OLLAMA_THINK",
        "OLLAMA_NUM_CTX",
    ):
        monkeypatch.delenv(name, raising=False)
    server = FakeOllamaServer()

    async def _enter(self: OllamaClient) -> OllamaClient:
        server.opened.append(self)
        self._http = httpx.AsyncClient(transport=httpx.MockTransport(server.handle))
        return self

    monkeypatch.setattr(OllamaClient, "__aenter__", _enter)
    monkeypatch.setattr(main, "get_async_client", lambda: None)
    monkeypatch.setattr(main, "embedding_model_mismatch", AsyncMock(return_value=None))
    return server


@asynccontextmanager
async def _started_app() -> AsyncIterator[AsyncClient]:
    """A client for the app after startup, with the warm-ups finished."""
    async with LifespanManager(app) as manager:
        await app.state.warmup_task
        async with AsyncClient(
            transport=ASGITransport(app=manager.app), base_url="http://test"
        ) as client:
            yield client


@pytest.fixture
async def warm_app(ollama_server: FakeOllamaServer):
    _override_both(warm=True)
    async with LifespanManager(app) as manager:
        yield manager.app
    app.dependency_overrides.clear()


@pytest.fixture
async def cold_app(ollama_server: FakeOllamaServer):
    _override_both(warm=False)
    async with LifespanManager(app) as manager:
        yield manager.app
    app.dependency_overrides.clear()


async def test_model_status_warm(warm_app) -> None:
    async with AsyncClient(
        transport=ASGITransport(app=warm_app), base_url="http://test"
    ) as client:
        response = await client.get("/model/status")
        assert response.status_code == 200
        body = response.json()
        assert body["warm"] is True
        assert body["model"] == "qwen3.5:4b"
        assert body["estimated_warmup_seconds"] is None
        assert body["answer_model"] == "answer-model"
        assert body["answer_model_warm"] is True


async def test_model_status_cold(cold_app) -> None:
    async with AsyncClient(
        transport=ASGITransport(app=cold_app), base_url="http://test"
    ) as client:
        response = await client.get("/model/status")
        assert response.status_code == 200
        body = response.json()
        assert body["warm"] is False
        assert body["model"] == "qwen3.5:4b"
        assert isinstance(body["estimated_warmup_seconds"], int)
        assert body["estimated_warmup_seconds"] > 0
        assert body["answer_model_warm"] is False


async def test_status_is_cold_while_only_the_rewrite_model_is_warm(
    ollama_server: FakeOllamaServer,
) -> None:
    """S3.3: rewrite model warm, answer model cold."""
    ollama_server.warm = {REWRITE_MODEL}
    async with _started_app() as client:
        response = await client.get("/model/status")

    assert response.status_code == 200
    assert response.json() == {
        "warm": False,
        "model": REWRITE_MODEL,
        "estimated_warmup_seconds": 120,
        "answer_model": ANSWER_MODEL,
        "answer_model_warm": False,
    }


async def test_status_is_cold_while_only_the_answer_model_is_warm(
    ollama_server: FakeOllamaServer,
) -> None:
    ollama_server.warm = {ANSWER_MODEL}
    async with _started_app() as client:
        body = (await client.get("/model/status")).json()

    assert body["warm"] is False
    assert body["estimated_warmup_seconds"] == 120
    assert body["answer_model_warm"] is True


async def test_status_is_warm_when_both_models_are_warm(
    ollama_server: FakeOllamaServer,
) -> None:
    ollama_server.warm = {REWRITE_MODEL, ANSWER_MODEL}
    async with _started_app() as client:
        body = (await client.get("/model/status")).json()

    assert body["warm"] is True
    assert body["estimated_warmup_seconds"] is None
    assert body["answer_model_warm"] is True


async def test_status_with_equal_names_reports_one_model(
    ollama_server: FakeOllamaServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OLLAMA_ANSWER_MODEL", REWRITE_MODEL)
    ollama_server.warm = {REWRITE_MODEL}
    async with _started_app() as client:
        body = (await client.get("/model/status")).json()

    assert body["warm"] is True
    assert body["model"] == body["answer_model"] == REWRITE_MODEL
    assert body["answer_model_warm"] is True
    assert ollama_server.ps_calls == 1


async def test_status_fields_match_the_contract(
    ollama_server: FakeOllamaServer,
) -> None:
    section = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))["model_status"]
    method, path = section["path"].split()
    types = {"bool": bool, "str": str, "int|null": (int, type(None))}
    async with _started_app() as client:
        body = (await client.request(method, path)).json()

    assert set(body) == set(section["fields"])
    for name, type_name in section["fields"].items():
        assert isinstance(body[name], types[type_name]), name


async def test_startup_warms_both_models_and_shutdown_closes_both_clients(
    ollama_server: FakeOllamaServer,
) -> None:
    async with _started_app():
        llm, answer_llm = app.state.llm, app.state.answer_llm
        assert llm is not answer_llm
        assert (llm.model, answer_llm.model) == (REWRITE_MODEL, ANSWER_MODEL)
        assert ollama_server.opened == [llm, answer_llm]
        assert llm._http is not None
        assert answer_llm._http is not None

    assert {load["model"] for load in ollama_server.loads} == {
        REWRITE_MODEL,
        ANSWER_MODEL,
    }
    assert len(ollama_server.loads) == 2
    for load in ollama_server.loads:
        assert load["options"] == {"num_ctx": 8192}
        assert load["keep_alive"] == -1
    assert llm._http is None
    assert answer_llm._http is None


async def test_startup_with_equal_names_opens_and_warms_one_client(
    ollama_server: FakeOllamaServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S3.2: equal names mean one model."""
    monkeypatch.setenv("OLLAMA_ANSWER_MODEL", REWRITE_MODEL)
    async with _started_app():
        llm = app.state.llm
        assert app.state.answer_llm is llm
        assert ollama_server.opened == [llm]

    assert [load["model"] for load in ollama_server.loads] == [REWRITE_MODEL]
    assert llm._http is None


async def test_failed_answer_warmup_keeps_the_app_up_and_cold(
    ollama_server: FakeOllamaServer,
) -> None:
    ollama_server.refuse = {ANSWER_MODEL}
    ollama_server.warm = {REWRITE_MODEL}
    async with _started_app() as client:
        response = await client.get("/model/status")

    assert response.status_code == 200
    assert response.json()["warm"] is False
    assert [load["model"] for load in ollama_server.loads] == [REWRITE_MODEL]


async def test_gemini_uses_one_client_for_both_steps(
    ollama_server: FakeOllamaServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _enter(self: GeminiClient) -> GeminiClient:
        return self  # no google-genai client is built

    monkeypatch.setattr(GeminiClient, "__aenter__", _enter)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.setenv("OLLAMA_ANSWER_MODEL", ANSWER_MODEL)
    async with _started_app() as client:
        assert app.state.answer_llm is app.state.llm
        body = (await client.get("/model/status")).json()

    assert body["model"] == body["answer_model"] == "gemini-test"
    assert body["warm"] is True
    assert ollama_server.opened == []
