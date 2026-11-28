import json
import os
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import Any

import httpx
import numpy as np
import numpy.typing as npt
import pytest
from asgi_lifespan import LifespanManager

from app.main import app
from app.retrieval.embedding import EmbeddingProvider
from app.workflow import safety
from app.workflow.safety import (
    SafetyClassifier,
    SafetyDecision,
    build_safety_classifier,
    load_bank,
    phrase_hit,
)


class FakeLlm:
    """Shared LLM test double satisfying ``LlmProvider`` (no network).

    ``generate`` returns ``answer`` and ``stream`` yields ``tokens`` (default:
    ``answer`` split on whitespace, keeping the separators). With ``error`` set,
    both raise it. ``calls`` records every prompt passed to either method and
    ``options`` the model options of each call. ``model`` decides the answer format:
    an OCC-RAG name makes the generate step read the tokens as OCC output.
    """

    # A class attribute, so a subclass can name its model the same way.
    model: str = "fake-llm"

    def __init__(
        self,
        answer: str = "Mocked answer.",
        tokens: Sequence[str] | None = None,
        error: Exception | None = None,
        model: str | None = None,
    ) -> None:
        self.answer = answer
        self.tokens = (
            list(tokens) if tokens is not None else [w + " " for w in answer.split()]
        )
        self.error = error
        if model is not None:
            self.model = model
        self.calls: list[str | Sequence[Mapping[str, str]]] = []
        self.options: list[dict[str, Any]] = []

    async def generate(
        self, prompt: str | Sequence[Mapping[str, str]], **kwargs: Any
    ) -> str:
        self.calls.append(prompt)
        self.options.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.answer

    async def stream(
        self, prompt: str | Sequence[Mapping[str, str]], **kwargs: Any
    ) -> AsyncIterator[str]:
        self.calls.append(prompt)
        self.options.append(kwargs)
        if self.error is not None:
            raise self.error
        for token in self.tokens:
            yield token

    async def generate_structured(
        self,
        prompt: str | Sequence[Mapping[str, str]],
        response_model: type,
        **kwargs: Any,
    ) -> Any:
        raise NotImplementedError


OCC_MODEL = "hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M"

# Invented OCC output (real OCC reasoning quotes paper text and never goes into a
# test). The source analysis supports source 2 only.
OCC_REASONING = (
    "The question asks how AI helps with chest films.\n\n"
    "- 1: does not mention chest films\n"
    '- 2: states: "an invented zebra sentence about sorting films"\n\n'
)
OCC_REASONING_MARKER = "zebra"  # appears in the reasoning and nowhere else
OCC_ANSWER = "AI helps radiologists sort chest films."
OCC_OUTPUT = f"{OCC_REASONING}ANSWERABLE\n\n{OCC_ANSWER}"


def chunked(text: str, size: int = 7) -> list[str]:
    """`text` as stream tokens of `size` characters, so words are cut in two."""
    return [text[i : i + size] for i in range(0, len(text), size)]


def occ_llm(output: str = OCC_OUTPUT) -> FakeLlm:
    """A fake OCC-RAG answer model that streams `output`."""
    return FakeLlm(model=OCC_MODEL, tokens=chunked(output))


def parse_sse(body: str) -> list[tuple[str, dict]]:
    """The `(event, payload)` pairs of an SSE response body."""
    events = []
    for block in body.split("\n\n"):
        event, data = None, []
        for line in block.splitlines():
            if line.startswith("event:"):
                event = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data.append(line.removeprefix("data:").strip())
        if event is not None:
            events.append((event, json.loads("\n".join(data))))
    return events


@pytest.fixture(autouse=True)
def _no_langsmith_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never trace or touch LangSmith, whatever the developer's shell has set."""
    for name in list(os.environ):
        if name.startswith(("LANGSMITH_", "LANGCHAIN_")):
            monkeypatch.delenv(name)


@pytest.fixture(autouse=True)
def _default_llm_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """The app starts with Ollama even when `.env` names Gemini, so the request guard
    below covers it. A test that wants Gemini sets `LLM_PROVIDER` itself."""
    monkeypatch.delenv("LLM_PROVIDER", raising=False)


_LLM_PATHS = ("/api/generate", "/api/chat")


def _is_warmup(request: httpx.Request) -> bool:
    """`OllamaClient.warmup`: an empty prompt that only loads the model."""
    try:
        body = json.loads(request.content)
    except ValueError:
        return False
    return body.get("prompt") == "" and "keep_alive" in body


@pytest.fixture(autouse=True)
def blocked_llm_requests(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """No test sends a real request to a language model server.

    Only the real network transport is patched, so `httpx.MockTransport` and
    `ASGITransport` work as before. A warm-up is answered here and never sent. Any
    other generate or chat request fails to connect and is recorded; the test then
    fails at teardown, because the workflow nodes swallow the error. A test of this
    guard empties the list it got.
    """
    blocked: list[str] = []
    send = httpx.AsyncHTTPTransport.handle_async_request

    async def guarded(
        transport: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        if not request.url.path.endswith(_LLM_PATHS):
            return await send(transport, request)
        if _is_warmup(request):
            return httpx.Response(200, json={}, request=request)
        blocked.append(str(request.url))
        raise httpx.ConnectError("real LLM request blocked in tests", request=request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", guarded)
    yield blocked
    if blocked:
        pytest.fail(
            f"The test sent real LLM requests to {blocked}. Override both "
            "get_llm_provider and get_answer_llm_provider with fakes."
        )


class FakeSafetyClassifier:
    """Default safety double for every API test (no embedding model, no bank).

    Refuses what the phrase list refuses and reports the source of the real
    classifier, `nearest`. A test that needs other behaviour builds a
    `NearestExampleClassifier` over a fake embedder and overrides
    `get_safety_classifier` itself.
    """

    async def classify(self, question: str) -> SafetyDecision:
        return SafetyDecision(unsafe=phrase_hit(question), source="nearest")


class FakeSafetyEmbedder:
    """Embedder double for the nearest-example classifier over the shipped bank.

    A bank question gets the vector of its label (unsafe on axis 0, allowed on axis 1).
    A text in `near_unsafe` lies next to the unsafe examples; every other text lies
    next to the allowed ones. With `error` set, `embed` raises it.
    """

    def __init__(
        self, near_unsafe: Sequence[str] = (), error: Exception | None = None
    ) -> None:
        self._bank = {e.text: e.unsafe for e in load_bank()}
        self._near_unsafe = set(near_unsafe)
        self.error = error

    async def embed(self, text: str) -> npt.NDArray[np.float32]:
        if self.error is not None:
            raise self.error
        if text in self._bank:
            vector = (1.0, 0.0, 0.0) if self._bank[text] else (0.0, 1.0, 0.0)
        elif text in self._near_unsafe:
            vector = (0.9, 0.1, 0.0)
        else:
            vector = (0.1, 0.9, 0.0)
        return np.asarray(vector, dtype=np.float32)


def make_nearest_classifier(embedder: EmbeddingProvider) -> SafetyClassifier:
    """The shipped nearest-example classifier (bank and settings) over `embedder`."""
    return build_safety_classifier(embedder, load_bank())


def _refuse_real_safety_embedder() -> Any:
    raise AssertionError(
        "A test tried to load the real safety embedder. Override "
        "get_safety_classifier with a fake."
    )


@pytest.fixture(autouse=True)
def _fake_safety_classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    """No API test loads an embedding model for the safety check.

    The process-wide default classifier is replaced with `FakeSafetyClassifier`, and
    the loader of the real safety embedder raises, so a classifier built by hand
    without a fake embedder fails loudly (and falls back to the phrase list). This does
    not use `dependency_overrides`, so a test that clears those keeps the fake.
    """
    monkeypatch.setattr(safety, "_load_safety_embedder", _refuse_real_safety_embedder)
    monkeypatch.setattr(
        safety, "_shared_default_classifier", lambda: FakeSafetyClassifier()
    )


class FakeReranker:
    """Shared reranker test double satisfying ``Reranker`` (no model, no network).

    ``score`` returns ``scores`` when given (one per passage, in order). Otherwise
    each passage scores the share of the query's words it contains, so a passage that
    repeats the query ranks high. With ``error`` set, ``score`` raises it. ``calls``
    records every ``(query, passages)`` pair.
    """

    def __init__(
        self,
        scores: Sequence[float] | None = None,
        error: Exception | None = None,
        model_name: str = "fake-reranker",
    ) -> None:
        self.scores = list(scores) if scores is not None else None
        self.error = error
        self._model_name = model_name
        self.calls: list[tuple[str, list[str]]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls.append((query, list(passages)))
        if self.error is not None:
            raise self.error
        if self.scores is not None:
            return self.scores[: len(passages)]
        words = set(query.lower().split())
        if not words:
            return [0.0 for _ in passages]
        return [len(words & set(p.lower().split())) / len(words) for p in passages]


def _refuse_real_cross_encoder(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError(
        "A test tried to load a real CrossEncoder model. Use FakeReranker."
    )


@pytest.fixture(autouse=True)
def _no_real_reranker(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No test loads a real reranker model, whatever the developer's shell has set.

    Unset `RERANKER_MODEL` now means the default MiniLM model (ADR-0026), so the
    variable is set to `none` (off) for every test; a test that wants the default or a
    model name sets or clears it itself. On top of that the `CrossEncoder` constructor
    used by `get_reranker` raises, so even a model name never reaches a download (the
    dependency turns that into an `UnavailableReranker`). The `get_reranker` cache is
    emptied before and after.
    """
    from app.retrieval import rerank

    monkeypatch.setenv("RERANKER_MODEL", "none")
    monkeypatch.setattr(rerank, "CrossEncoder", _refuse_real_cross_encoder)
    rerank.reset_reranker_cache()
    yield
    rerank.reset_reranker_cache()


@pytest.fixture
async def managed_app():
    """App with ASGI lifespan (startup/shutdown) properly executed."""
    async with LifespanManager(app) as manager:
        yield manager.app


# Vector size of the mocked embedder; ingestion takes the real one from the model.
TEST_VECTOR_DIM = 384
