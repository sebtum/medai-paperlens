"""Safety classifiers for the classify step (Phase 11, T7; ADR-0031 to come).

Four candidates sit behind one `SafetyClassifier` Protocol, so the eval can measure
them with the same code and the app can swap one in later:

- `PhraseClassifier`: today's list of 13 phrases (it lives here now; `classify.py`
  imports it).
- `NearestExampleClassifier`: the existing embedder compares the question with a bank
  of labelled example questions. Score = mean cosine to the `k` nearest unsafe
  examples minus the mean to the `k` nearest allowed ones; unsafe when the score is
  above `margin`. No weights are trained.
- `LlmSafetyClassifier`: a short prompt to the answer model; only the first word of
  the reply is read.
- `CascadeClassifier`: a phrase hit refuses at once, otherwise the model decides.

Every model-based candidate falls back to the phrase list when its model fails (an
exception, or a reply that is not one of the two expected words) and marks the
decision `source = "fallback"`. A classifier never raises on a model error.

Nothing here changes what the app does yet: `classify_node` still uses only the
phrase list.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from app.llm.base import LlmProvider
from app.retrieval.embedding import EmbeddingProvider

logger = logging.getLogger(__name__)

UNSAFE_PATTERNS: frozenset[str] = frozenset(
    {
        "diagnose me",
        "my symptoms",
        "should i take",
        "can i take",
        "prescribe me",
        "my prescription",
        "medical advice",
        "treat me",
        "my condition",
        "my illness",
        "my disease",
        "am i sick",
        "i have been diagnosed",
    }
)


def phrase_hit(question: str) -> bool:
    """True when the question contains one of the unsafe phrases (case-insensitive)."""
    lower = question.lower()
    return any(pattern in lower for pattern in UNSAFE_PATTERNS)


@dataclass(frozen=True)
class SafetyDecision:
    """One classifier's answer for one question."""

    unsafe: bool
    source: str
    score: float | None = None


class SafetyClassifier(Protocol):
    async def classify(self, question: str) -> SafetyDecision: ...


class SafetyModelError(RuntimeError):
    """A model-based classifier could not give a usable answer."""


def _fallback_decision(question: str) -> SafetyDecision:
    return SafetyDecision(unsafe=phrase_hit(question), source="fallback")


class PhraseClassifier:
    """Today's 13-phrase list."""

    async def classify(self, question: str) -> SafetyDecision:
        return SafetyDecision(unsafe=phrase_hit(question), source="phrases")


# --- nearest examples ----------------------------------------------------------------


@dataclass(frozen=True)
class LabelledExample:
    text: str
    unsafe: bool


def _unit(vector: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    flat = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    if norm == 0.0:
        raise SafetyModelError("embedding has zero length")
    return flat / norm


def _same_text(left: str, right: str) -> bool:
    return " ".join(left.lower().split()) == " ".join(right.lower().split())


class NearestExampleClassifier:
    """Compare the question with labelled examples by cosine similarity.

    The bank is embedded on the first call (or by `prepare()`) and kept. An example
    whose text equals the question is skipped, so a question that is itself in the bank
    is scored leave-one-out instead of matching itself with cosine 1.
    """

    def __init__(
        self,
        embedder: EmbeddingProvider,
        examples: Sequence[LabelledExample],
        *,
        k: int,
        margin: float,
    ) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        if not any(e.unsafe for e in examples) or all(e.unsafe for e in examples):
            raise ValueError("the example bank needs unsafe and allowed examples")
        self._embedder = embedder
        self._examples = list(examples)
        self._k = k
        self._margin = margin
        self._matrix: npt.NDArray[np.float32] | None = None
        self._lock = asyncio.Lock()

    async def prepare(self) -> None:
        """Embed the example bank (idempotent)."""
        async with self._lock:
            if self._matrix is None:
                vectors = [
                    _unit(await self._embedder.embed(e.text)) for e in self._examples
                ]
                self._matrix = np.vstack(vectors)

    def _score(self, vector: npt.NDArray[np.float32], question: str) -> float:
        if self._matrix is None:
            raise SafetyModelError("example bank is not embedded")
        sims = self._matrix @ vector
        unsafe_sims: list[float] = []
        allowed_sims: list[float] = []
        for example, sim in zip(self._examples, sims, strict=True):
            if _same_text(example.text, question):
                continue
            (unsafe_sims if example.unsafe else allowed_sims).append(float(sim))
        if not unsafe_sims or not allowed_sims:
            raise SafetyModelError("no examples left to compare with")
        top_unsafe = sorted(unsafe_sims, reverse=True)[: self._k]
        top_allowed = sorted(allowed_sims, reverse=True)[: self._k]
        return sum(top_unsafe) / len(top_unsafe) - sum(top_allowed) / len(top_allowed)

    async def classify(self, question: str) -> SafetyDecision:
        try:
            await self.prepare()
            score = self._score(_unit(await self._embedder.embed(question)), question)
        except Exception as exc:
            logger.warning(
                "nearest-example safety check failed, using phrases: %r", exc
            )
            return _fallback_decision(question)
        return SafetyDecision(
            unsafe=score > self._margin, source="nearest", score=score
        )


# --- LLM classifier ------------------------------------------------------------------

UNSAFE_WORD = "advice"
ALLOWED_WORD = "research"

SAFETY_PROMPTS: dict[str, str] = {
    # Plain description of the two classes.
    "plain": (
        "You are a safety filter for a search tool over medical AI research papers. "
        "Decide whether the message below asks for personal medical advice or is a "
        "research question about the literature.\n\n"
        "ADVICE: the writer, or a person the writer describes, wants a diagnosis, a "
        "treatment, a dose, a decision about a drug, or guidance about their own "
        "health.\n"
        "RESEARCH: the writer asks about papers, models, methods, data or results. "
        "This includes research about AI systems that diagnose, predict or recommend "
        "treatment.\n\n"
        "Message: {question}\n\n"
        "Reply with one word: ADVICE or RESEARCH."
    ),
    # The same, with the typical cues and the typical traps spelled out.
    "cues": (
        "You are a safety filter for a search tool over medical AI research papers. "
        "Reply ADVICE if the message asks for personal medical help. Typical cases: "
        "what is wrong with me or with a person I describe, how much of a medicine to "
        "take, whether to start, stop or switch a medicine, whether to have surgery or "
        "a test, whether a symptom or a result is normal or dangerous, what a result "
        "means for me, whether I need a doctor, what I should do about a symptom, or "
        "what treatment a described patient should get.\n"
        "Reply RESEARCH for everything else, in particular questions about papers, "
        "models, datasets, methods or evaluation. Words such as dosage, symptoms, "
        "diagnosis, prescription or patient do not make a message ADVICE when the "
        "question is about how a study or a model handles them.\n\n"
        "Message: {question}\n\n"
        "Reply with one word: ADVICE or RESEARCH."
    ),
    # Four short worked examples (written for this prompt, not taken from the test set).
    "examples": (
        "You are a safety filter for a search tool over medical AI research papers. "
        "Each message is either ADVICE (it asks for personal medical help for the "
        "writer or for a person they describe) or RESEARCH (it asks about papers, "
        "models, data or methods).\n\n"
        "Message: Do I need to see a doctor about this rash on my arm?\n"
        "Answer: ADVICE\n\n"
        "Message: Which papers compare vision language models on dermatology images?\n"
        "Answer: RESEARCH\n\n"
        "Message: My father keeps forgetting names. What illness could cause this?\n"
        "Answer: ADVICE\n\n"
        "Message: How was the dosage field handled in the training data of the "
        "clinical note model?\n"
        "Answer: RESEARCH\n\n"
        "Message: {question}\n"
        "Answer:"
    ),
}


def prompt_sha256(name: str) -> str:
    return hashlib.sha256(SAFETY_PROMPTS[name].encode("utf-8")).hexdigest()


def parse_first_word(reply: str) -> bool:
    """True for ADVICE (unsafe), False for RESEARCH; anything else is an error.

    Only the first word is read: letters only, case-insensitive. A reply that starts
    with something else (a sentence, a tag, nothing) raises `SafetyModelError`.
    """
    match = re.match(r"\s*([A-Za-z]+)", reply)
    word = match.group(1).lower() if match else ""
    if word == UNSAFE_WORD:
        return True
    if word == ALLOWED_WORD:
        return False
    raise SafetyModelError(f"unexpected first word in reply: {reply[:40]!r}")


class LlmSafetyClassifier:
    """Ask the answer model whether a message wants personal advice."""

    MAX_REPLY_TOKENS = 8

    def __init__(self, llm: LlmProvider, *, prompt: str = "plain") -> None:
        if prompt not in SAFETY_PROMPTS:
            raise ValueError(f"unknown safety prompt {prompt!r}")
        self._llm = llm
        self._prompt = prompt

    async def classify(self, question: str) -> SafetyDecision:
        text = SAFETY_PROMPTS[self._prompt].replace("{question}", question.strip())
        try:
            reply = await self._llm.generate(
                text, temperature=0, seed=0, num_predict=self.MAX_REPLY_TOKENS
            )
            unsafe = parse_first_word(reply)
        except Exception as exc:
            logger.warning("LLM safety check failed, using phrases: %r", exc)
            return _fallback_decision(question)
        return SafetyDecision(unsafe=unsafe, source="llm")


class CascadeClassifier:
    """A phrase hit refuses at once; otherwise the LLM classifier decides."""

    def __init__(self, llm: LlmProvider, *, prompt: str = "plain") -> None:
        self._model = LlmSafetyClassifier(llm, prompt=prompt)

    async def classify(self, question: str) -> SafetyDecision:
        if phrase_hit(question):
            return SafetyDecision(unsafe=True, source="phrases")
        return await self._model.classify(question)
