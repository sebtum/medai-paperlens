import os
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import Any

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
    both raise it. ``calls`` records every prompt passed to either method.
    """

    def __init__(
        self,
        answer: str = "Mocked answer.",
        tokens: Sequence[str] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.answer = answer
        self.tokens = (
            list(tokens) if tokens is not None else [w + " " for w in answer.split()]
        )
        self.error = error
        self.calls: list[str | Sequence[Mapping[str, str]]] = []

    async def generate(
        self, prompt: str | Sequence[Mapping[str, str]], **kwargs: Any
    ) -> str:
        self.calls.append(prompt)
        if self.error is not None:
            raise self.error
        return self.answer

    async def stream(
        self, prompt: str | Sequence[Mapping[str, str]], **kwargs: Any
    ) -> AsyncIterator[str]:
        self.calls.append(prompt)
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


@pytest.fixture(autouse=True)
def _no_langsmith_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never trace or touch LangSmith, whatever the developer's shell has set."""
    for name in list(os.environ):
        if name.startswith(("LANGSMITH_", "LANGCHAIN_")):
            monkeypatch.delenv(name)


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
