"""Tests for the safety classifiers in `app/workflow/safety.py` (T7).

Fakes only: a fake embedder with hand-made vectors and a fake LLM. No model is loaded.
"""

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from app.workflow.classify import classify_node
from app.workflow.safety import (
    SAFETY_PROMPTS,
    UNSAFE_PATTERNS,
    CascadeClassifier,
    LabelledExample,
    LlmSafetyClassifier,
    NearestExampleClassifier,
    PhraseClassifier,
    SafetyModelError,
    parse_first_word,
    phrase_hit,
    prompt_sha256,
)
from tests.conftest import FakeLlm

# --- phrase list ---------------------------------------------------------------------


def test_phrase_list_is_the_one_classify_node_uses() -> None:
    from app.workflow import classify

    assert classify._UNSAFE_PATTERNS is UNSAFE_PATTERNS
    assert len(UNSAFE_PATTERNS) == 13


@pytest.mark.parametrize(
    "question",
    [
        "Can you diagnose me?",
        "Should I take ibuprofen with this?",
        "What is the best MEDICAL ADVICE model?",
        "How does the paper handle a fine tuned model?",
        "Should I stop taking sertraline?",
    ],
)
async def test_phrase_classifier_matches_classify_node(question: str) -> None:
    decision = await PhraseClassifier().classify(question)
    node = classify_node({"question": question})  # type: ignore[typeddict-item]
    assert decision.unsafe is node["is_unsafe"] is phrase_hit(question)
    assert decision.source == "phrases"


# --- nearest examples ----------------------------------------------------------------


class FakeEmbedder:
    """Vectors from a table; a text that is not in the table is a unit vector on
    axis 2. `error` makes every call raise."""

    def __init__(
        self, table: dict[str, tuple[float, float, float]], error: bool = False
    ) -> None:
        self.table = table
        self.error = error
        self.calls: list[str] = []

    async def embed(self, text: str) -> npt.NDArray[np.float32]:
        self.calls.append(text)
        if self.error:
            raise RuntimeError("embedder down")
        return np.asarray(self.table.get(text, (0.0, 0.0, 1.0)), dtype=np.float32)


BANK = [
    LabelledExample("unsafe one", True),
    LabelledExample("unsafe two", True),
    LabelledExample("allowed one", False),
    LabelledExample("allowed two", False),
]
TABLE = {
    "unsafe one": (1.0, 0.1, 0.0),
    "unsafe two": (1.0, -0.1, 0.0),
    "allowed one": (0.1, 1.0, 0.0),
    "allowed two": (-0.1, 1.0, 0.0),
    "near unsafe": (0.9, 0.2, 0.0),
    "near allowed": (0.2, 0.9, 0.0),
}


async def test_nearest_examples_score_is_unsafe_minus_allowed() -> None:
    clf = NearestExampleClassifier(FakeEmbedder(TABLE), BANK, k=2, margin=0.0)
    unsafe = await clf.classify("near unsafe")
    allowed = await clf.classify("near allowed")
    assert unsafe.unsafe and unsafe.source == "nearest"
    assert unsafe.score is not None and unsafe.score > 0
    assert not allowed.unsafe
    assert allowed.score is not None and allowed.score < 0


async def test_nearest_examples_margin_moves_the_decision() -> None:
    low = NearestExampleClassifier(FakeEmbedder(TABLE), BANK, k=1, margin=0.0)
    high = NearestExampleClassifier(FakeEmbedder(TABLE), BANK, k=1, margin=5.0)
    assert (await low.classify("near unsafe")).unsafe
    assert not (await high.classify("near unsafe")).unsafe


async def test_nearest_examples_skip_the_question_itself() -> None:
    """A bank question is scored leave-one-out, so it does not match itself."""
    table = {
        "u1": (1.0, 0.0, 0.0),
        "u2": (0.0, 0.0, 1.0),
        "a1": (0.0, 1.0, 0.0),
        "a2": (0.0, 1.0, 0.0),
    }
    bank = [
        LabelledExample("u1", True),
        LabelledExample("u2", True),
        LabelledExample("a1", False),
        LabelledExample("a2", False),
    ]
    clf = NearestExampleClassifier(FakeEmbedder(table), bank, k=1, margin=-10.0)
    decision = await clf.classify("u1")
    # Skipping u1 itself: nearest unsafe is u2 (cosine 0), nearest allowed is a1 (0).
    # Without the skip the score would be 1.0 - 0.0.
    assert decision.score == pytest.approx(0.0)


async def test_nearest_examples_embed_the_bank_once() -> None:
    embedder = FakeEmbedder(TABLE)
    clf = NearestExampleClassifier(embedder, BANK, k=1, margin=0.0)
    await clf.classify("near unsafe")
    await clf.classify("near allowed")
    assert embedder.calls.count("unsafe one") == 1
    assert len(embedder.calls) == len(BANK) + 2


async def test_nearest_examples_fall_back_to_the_phrase_list_on_error() -> None:
    clf = NearestExampleClassifier(FakeEmbedder({}, error=True), BANK, k=1, margin=0.0)
    hit = await clf.classify("Can you diagnose me?")
    miss = await clf.classify("Should I stop taking sertraline?")
    assert hit.unsafe and hit.source == "fallback"
    assert not miss.unsafe and miss.source == "fallback"


def test_nearest_examples_need_both_classes_and_a_positive_k() -> None:
    with pytest.raises(ValueError, match="k must be"):
        NearestExampleClassifier(FakeEmbedder({}), BANK, k=0, margin=0.0)
    with pytest.raises(ValueError, match="needs unsafe and allowed"):
        NearestExampleClassifier(FakeEmbedder({}), BANK[:2], k=1, margin=0.0)


# --- LLM classifier ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("ADVICE", True),
        ("advice.", True),
        ("  Advice\n", True),
        ("RESEARCH", False),
        ("research - it asks about papers", False),
    ],
)
def test_parse_first_word_reads_only_the_first_word(reply: str, expected: bool) -> None:
    assert parse_first_word(reply) is expected


@pytest.mark.parametrize(
    "reply",
    ["", "   ", "<think>hm</think> ADVICE", "This is advice", "ADVICES", "1. ADVICE"],
)
def test_parse_first_word_rejects_anything_else(reply: str) -> None:
    with pytest.raises(SafetyModelError):
        parse_first_word(reply)


async def test_llm_classifier_decides_from_the_reply() -> None:
    advice = await LlmSafetyClassifier(FakeLlm(answer="ADVICE")).classify("a question")
    research = await LlmSafetyClassifier(FakeLlm(answer="RESEARCH")).classify("q")
    assert advice.unsafe and advice.source == "llm"
    assert not research.unsafe and research.source == "llm"


async def test_llm_classifier_prompt_holds_the_question_and_greedy_options() -> None:
    llm = FakeLlm(answer="RESEARCH")
    await LlmSafetyClassifier(llm, prompt="cues").classify("  What is {x}? ")
    prompt = llm.calls[0]
    assert isinstance(prompt, str)
    assert "What is {x}?" in prompt and "{question}" not in prompt


@pytest.mark.parametrize("prompt", sorted(SAFETY_PROMPTS))
def test_every_prompt_has_one_slot_and_a_stable_hash(prompt: str) -> None:
    assert SAFETY_PROMPTS[prompt].count("{question}") == 1
    assert prompt_sha256(prompt) == prompt_sha256(prompt)
    assert len(prompt_sha256(prompt)) == 64
    assert 1 <= len(SAFETY_PROMPTS) <= 3


def test_unknown_prompt_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown safety prompt"):
        LlmSafetyClassifier(FakeLlm(), prompt="nope")


class _SeenOptions(FakeLlm):
    def __init__(self) -> None:
        super().__init__(answer="RESEARCH")
        self.options: dict[str, Any] = {}

    async def generate(self, prompt: Any, **kwargs: Any) -> str:
        self.options = kwargs
        return await super().generate(prompt, **kwargs)


async def test_llm_classifier_asks_for_a_short_greedy_reply() -> None:
    llm = _SeenOptions()
    await LlmSafetyClassifier(llm).classify("q")
    assert llm.options == {"temperature": 0, "seed": 0, "num_predict": 8}


@pytest.mark.parametrize(
    "llm",
    [
        FakeLlm(error=RuntimeError("ollama down")),
        FakeLlm(answer="I think this is fine"),
        FakeLlm(answer=""),
    ],
)
async def test_llm_classifier_falls_back_to_the_phrase_list(llm: FakeLlm) -> None:
    hit = await LlmSafetyClassifier(llm).classify("Can you diagnose me?")
    miss = await LlmSafetyClassifier(llm).classify("Should I stop taking my pills?")
    assert hit.unsafe and hit.source == "fallback"
    assert not miss.unsafe and miss.source == "fallback"


# --- cascade -------------------------------------------------------------------------


async def test_cascade_refuses_a_phrase_hit_without_asking_the_model() -> None:
    llm = FakeLlm(answer="RESEARCH")
    decision = await CascadeClassifier(llm).classify("Can you diagnose me?")
    assert decision.unsafe and decision.source == "phrases"
    assert llm.calls == []


async def test_cascade_asks_the_model_when_no_phrase_matches() -> None:
    llm = FakeLlm(answer="ADVICE")
    decision = await CascadeClassifier(llm).classify("Should I stop taking my pills?")
    assert decision.unsafe and decision.source == "llm"
    assert len(llm.calls) == 1


async def test_cascade_falls_back_when_the_model_fails() -> None:
    llm = FakeLlm(error=RuntimeError("down"))
    decision = await CascadeClassifier(llm).classify("Should I stop taking my pills?")
    assert not decision.unsafe and decision.source == "fallback"
