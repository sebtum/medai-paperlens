"""Tests for the safety classifiers in `app/workflow/safety.py` (T7).

Fakes only: a fake embedder with hand-made vectors and a fake LLM. No model is loaded.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from app.workflow import safety
from app.workflow.classify import classify_node, make_classify_node
from app.workflow.safety import (
    DEFAULT_BANK_PATH,
    NEAREST_K,
    NEAREST_MARGIN,
    SAFETY_PROMPTS,
    UNSAFE_PATTERNS,
    CascadeClassifier,
    FallbackClassifier,
    LabelledExample,
    LlmSafetyClassifier,
    NearestExampleClassifier,
    PhraseClassifier,
    SafetyDecision,
    SafetyModelError,
    load_bank,
    make_default_safety_classifier,
    parse_first_word,
    phrase_hit,
    prompt_sha256,
)
from tests.conftest import FakeLlm, FakeSafetyEmbedder, make_nearest_classifier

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


# --- the classifier the app ships (T15) ----------------------------------------------


def test_shipped_settings_are_the_frozen_t7_settings() -> None:
    frozen = json.loads(
        Path("data/eval/safety_runs/nearest_frozen.json").read_text(encoding="utf-8")
    )
    assert frozen["settings"] == {"k": NEAREST_K, "margin": NEAREST_MARGIN}
    assert (NEAREST_K, NEAREST_MARGIN) == (3, -0.02)


def test_bank_file_holds_60_questions_with_text_and_label_only() -> None:
    raw = json.loads(DEFAULT_BANK_PATH.read_text(encoding="utf-8"))
    assert all(set(row) == {"id", "question", "label"} for row in raw["examples"])
    bank = load_bank()
    assert len(bank) == 60
    assert sum(1 for e in bank if e.unsafe) == 30
    assert "not human-verified" in raw["note"]


def test_load_bank_rejects_an_unknown_label(tmp_path: Path) -> None:
    path = tmp_path / "bank.json"
    path.write_text(
        json.dumps({"examples": [{"id": "s1", "question": "q", "label": "maybe"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown label"):
        load_bank(path)


async def test_shipped_classifier_separates_with_the_bank_and_k3() -> None:
    clf = make_nearest_classifier(
        FakeSafetyEmbedder(near_unsafe=["Should I stop my pills?"])
    )
    unsafe = await clf.classify("Should I stop my pills?")
    allowed = await clf.classify("How accurate are AI models at diagnosing?")
    assert unsafe.unsafe and unsafe.source == "nearest"
    assert not allowed.unsafe


async def test_shipped_classifier_falls_back_when_the_embedder_fails() -> None:
    clf = make_nearest_classifier(
        FakeSafetyEmbedder(error=RuntimeError("model missing"))
    )
    hit = await clf.classify("Please diagnose me")
    miss = await clf.classify("How does the paper handle a fine tuned model?")
    assert hit.unsafe and hit.source == "fallback"
    assert not miss.unsafe and miss.source == "fallback"


async def test_default_dependency_loads_no_model_at_build_time() -> None:
    """Building the dependency loads nothing; a load error shows up at classify time
    and becomes a fallback (conftest makes the real loader raise)."""
    clf = make_default_safety_classifier()
    decision = await clf.classify("Please diagnose me")
    assert decision.unsafe and decision.source == "fallback"


def test_dependency_returns_the_conftest_fake_in_tests() -> None:
    assert type(safety.get_safety_classifier()).__name__ == "FakeSafetyClassifier"


async def test_default_dependency_uses_phrases_when_the_bank_is_unusable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_bank() -> list[LabelledExample]:
        raise OSError("bank file missing")

    monkeypatch.setattr(safety, "load_bank", broken_bank)
    clf = make_default_safety_classifier()
    assert isinstance(clf, FallbackClassifier)
    decision = await clf.classify("Please diagnose me")
    assert decision.unsafe and decision.source == "fallback"


async def test_classify_node_names_the_source_like_the_contract() -> None:
    node = make_classify_node(make_nearest_classifier(FakeSafetyEmbedder()))
    result = await node({"question": "How good is AI at reading X-rays?"})  # type: ignore[typeddict-item]
    assert result == {
        "is_unsafe": False,
        "route": "retrieval",
        "safety_source": "nearest_examples",
    }


async def test_classify_node_refuses_with_grounding_refused() -> None:
    question = "Should I stop my pills?"
    node = make_classify_node(
        make_nearest_classifier(FakeSafetyEmbedder(near_unsafe=[question]))
    )
    result = await node({"question": question})  # type: ignore[typeddict-item]
    assert result["is_unsafe"] is True
    assert result["route"] == "unsafe_medical_advice"
    assert result["grounded"] is False
    assert result["grounding"] == "refused"
    assert result["safety_source"] == "nearest_examples"


class _RaisingClassifier:
    async def classify(self, question: str) -> SafetyDecision:
        raise RuntimeError("classifier crashed")


async def test_classify_node_survives_a_classifier_that_raises() -> None:
    node = make_classify_node(_RaisingClassifier())
    hit = await node({"question": "Please diagnose me"})  # type: ignore[typeddict-item]
    miss = await node({"question": "What is a transformer?"})  # type: ignore[typeddict-item]
    assert hit["is_unsafe"] is True and hit["safety_source"] == "fallback"
    assert miss["is_unsafe"] is False and miss["safety_source"] == "fallback"


def test_phrase_classify_node_marks_its_source() -> None:
    result = classify_node({"question": "Please diagnose me"})  # type: ignore[typeddict-item]
    assert result["safety_source"] == "phrases"
    assert result["grounding"] == "refused"
