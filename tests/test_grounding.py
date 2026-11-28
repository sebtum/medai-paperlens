import math
import threading
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from app.models.query import Citation
from app.workflow import grounding
from app.workflow.grounding import (
    CITATION_STATUSES,
    GROUNDING_STATUSES,
    NOT_COVERED_SENTENCE,
    SUPPORT_RETRY_SECONDS,
    NliModel,
    SupportChecker,
    SupportCheckError,
    check_citations,
    extract_markers,
    get_support_checker,
    reset_support_checker,
    split_sentences,
    strip_markers,
)


@pytest.fixture(autouse=True)
def _no_real_nli_model(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No test in this module downloads or loads a real NLI model.

    The default loader raises, so a `SupportChecker` built without a fake loader fails
    the test loudly instead of fetching a model from Hugging Face.
    """

    def refuse(model_name: str) -> NliModel:
        raise AssertionError(f"a test tried to load the real NLI model {model_name!r}")

    monkeypatch.setattr(grounding, "_load_cross_encoder", refuse)
    reset_support_checker()
    yield
    reset_support_checker()


# --- constants ---------------------------------------------------------------------


def test_not_covered_sentence_is_the_fixed_text() -> None:
    assert NOT_COVERED_SENTENCE == "The provided papers do not cover this question."


def test_citation_statuses_are_part_of_the_grounding_values() -> None:
    assert set(CITATION_STATUSES) < set(GROUNDING_STATUSES)
    assert set(GROUNDING_STATUSES) - set(CITATION_STATUSES) == {
        "no_evidence",
        "truncated",
        "unsupported",
        "error",
        "refused",
    }


# --- markers -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Claim [1].", (1,)),
        ("Claim [1, 3].", (1, 3)),
        ("Claim [1,3].", (1, 3)),
        ("Claim [1][3].", (1, 3)),
        ("Claim [1-3].", (1, 2, 3)),
        ("Claim [1\u20132].", (1, 2)),  # en dash
        ("Claim [1, 3-4].", (1, 3, 4)),
        ("Claim [ 2 ].", (2,)),
        ("Claim [2] and again [2].", (2,)),  # distinct, first-seen order
        ("Claim [3] then [1].", (3, 1)),
        ("Claim [sic] [a] [].", ()),
        ("No marker.", ()),
        ("Claim [0].", (0,)),
        ("Claim [5-3].", (5, 3)),  # reversed range keeps its ends
    ],
)
def test_extract_markers(text: str, expected: tuple[int, ...]) -> None:
    assert extract_markers(text) == expected


def test_extract_markers_does_not_expand_an_absurd_range() -> None:
    assert extract_markers("Claim [1-99999].") == (1, 99999)


def test_strip_markers_leaves_clean_text() -> None:
    assert strip_markers("Claim one [1, 2]. Claim two [3].") == "Claim one. Claim two."
    assert strip_markers("A [1][2] b") == "A b"


# --- sentence splitter -------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One. Two.", ["One.", "Two."]),
        ("One! Two? Three.", ["One!", "Two?", "Three."]),
        ("It is so [1]. Then more [2].", ["It is so [1].", "Then more [2]."]),
        # a marker after the full stop belongs to the sentence it follows
        ("It is so. [1] Then more. [2]", ["It is so. [1]", "Then more. [2]"]),
        ("It is so.[1] Then more.", ["It is so.[1]", "Then more."]),
        # abbreviations, figures and pages do not end a sentence
        (
            "Models differ, e.g. CNNs and ViTs. Next.",
            ["Models differ, e.g. CNNs and ViTs.", "Next."],
        ),
        ("That is, i.e. the same. Next.", ["That is, i.e. the same.", "Next."]),
        ("See Fig. 3 for details. Next.", ["See Fig. 3 for details.", "Next."]),
        ("Shown on p. 4 of the paper. Next.", ["Shown on p. 4 of the paper.", "Next."]),
        ("Models vs. humans differ. Next.", ["Models vs. humans differ.", "Next."]),
        # decimals and versions
        ("The AUC was 0.95. Next.", ["The AUC was 0.95.", "Next."]),
        ("Version 3.5 is used. Next.", ["Version 3.5 is used.", "Next."]),
        # initials and "et al." before a lowercase word
        ("J. Smith reported it. Next.", ["J. Smith reported it.", "Next."]),
        ("Smith et al. reported it. Next.", ["Smith et al. reported it.", "Next."]),
        # a lowercase start after a full stop is not a new sentence
        (
            "It rose by 5 percent. and then fell.",
            ["It rose by 5 percent. and then fell."],
        ),
        # quotes and brackets stay with their sentence
        ('He said "done." Then left.', ['He said "done."', "Then left."]),
        ("It works (see Fig. 2). Then more.", ["It works (see Fig. 2).", "Then more."]),
        # no final full stop, extra whitespace
        ("One.  Two without stop", ["One.", "Two without stop"]),
        ("", []),
        ("   ", []),
    ],
)
def test_split_sentences(text: str, expected: list[str]) -> None:
    assert split_sentences(text) == expected


# --- check_citations: the plain cases ----------------------------------------------


def test_cited_answer_is_ok_and_reports_numbers_per_sentence() -> None:
    answer = "A is true [1]. B is true [2, 3]. C is true [1][3]."

    check = check_citations(answer, 3)

    assert check.status == "ok"
    assert [s.cited for s in check.sentences] == [(1,), (2, 3), (1, 3)]
    assert check.cited_numbers == (1, 2, 3)
    assert check.bad_numbers == ()
    assert check.says_not_covered is False


def test_sentence_claim_has_no_markers() -> None:
    check = check_citations("A is true [1].", 1)

    assert check.sentences[0].claim == "A is true."
    assert check.sentences[0].text == "A is true [1]."


def test_range_marker_cites_every_number_in_it() -> None:
    check = check_citations("A and B are true [1-2].", 2)

    assert check.status == "ok"
    assert check.sentences[0].cited == (1, 2)


def test_empty_answer_is_no_markers() -> None:
    for answer in ("", "   \n\n  "):
        check = check_citations(answer, 5)
        assert check.status == "no_markers"
        assert check.sentences == ()


def test_answer_without_markers() -> None:
    assert check_citations("Models work well. They are fast.", 5).status == "no_markers"


# --- check_citations: bad markers --------------------------------------------------


def test_marker_zero_is_bad() -> None:
    check = check_citations("A is true [0].", 3)

    assert check.status == "bad_marker"
    assert check.bad_numbers == (0,)


def test_marker_above_the_evidence_count_is_bad() -> None:
    check = check_citations("A [1]. B [4].", 3)

    assert check.status == "bad_marker"
    assert check.bad_numbers == (4,)


def test_marker_at_the_evidence_count_is_fine() -> None:
    assert check_citations("A [3].", 3).status == "ok"


def test_range_reaching_past_the_evidence_is_bad() -> None:
    check = check_citations("A [2-4].", 3)

    assert check.status == "bad_marker"
    assert check.bad_numbers == (4,)


def test_any_marker_is_bad_when_there_is_no_evidence() -> None:
    assert check_citations("A [1].", 0).status == "bad_marker"


def test_bad_marker_beats_an_uncited_paragraph() -> None:
    answer = "Good [1].\n\nTwo sentences. No marker here."

    assert (
        check_citations(answer.replace("Good [1]", "Good [9]"), 3).status
        == "bad_marker"
    )


# --- check_citations: paragraphs ---------------------------------------------------


def test_one_sentence_paragraph_without_marker_is_allowed() -> None:
    answer = "First paragraph is cited [1]. Second sentence [2].\n\nIn short, it works."

    assert check_citations(answer, 2).status == "ok"


def test_multi_sentence_paragraph_without_marker_is_uncited() -> None:
    answer = (
        "First paragraph is cited [1].\n\nThis one has no marker. It has two sentences."
    )

    check = check_citations(answer, 2)

    assert check.status == "uncited_paragraph"
    assert check.uncited_paragraphs == (1,)


def test_one_marker_anywhere_in_a_paragraph_is_enough() -> None:
    answer = "First claim. Second claim [1]. Third claim."

    assert check_citations(answer, 2).status == "ok"


def test_uncited_paragraphs_are_numbered_from_zero() -> None:
    answer = "A one. A two.\n\nB one [1].\n\nC one. C two."

    check = check_citations(answer, 1)

    assert check.uncited_paragraphs == (0, 2)


# --- check_citations: markdown -----------------------------------------------------


def test_bullets_are_separate_sentences_even_without_final_stops() -> None:
    answer = "- First finding [1]\n- Second finding [2]\n- Third finding [1]"

    check = check_citations(answer, 2)

    assert check.status == "ok"
    assert [s.cited for s in check.sentences] == [(1,), (2,), (1,)]
    assert check.sentences[0].text == "First finding [1]"


def test_numbered_list_items_are_not_split_at_the_number() -> None:
    check = check_citations("1. First finding [1]\n2. Second finding [2]", 2)

    assert [s.text for s in check.sentences] == [
        "First finding [1]",
        "Second finding [2]",
    ]
    assert check.status == "ok"


def test_bullet_list_without_any_marker_is_uncited() -> None:
    check = check_citations("- First finding\n- Second finding\n\nCited [1].", 1)

    assert check.status == "uncited_paragraph"
    assert check.uncited_paragraphs == (0,)


def test_headings_are_not_sentences() -> None:
    answer = (
        "## Summary\n\nThe model works [1]. It is fast [1].\n\n"
        "### Limits\n\nSmall data [2]."
    )

    check = check_citations(answer, 2)

    assert check.status == "ok"
    assert len(check.sentences) == 3


def test_wrapped_lines_in_a_paragraph_join_into_one_sentence() -> None:
    check = check_citations("The model works\nacross many sites [1].", 1)

    assert [s.text for s in check.sentences] == [
        "The model works across many sites [1]."
    ]


def test_abbreviations_and_decimals_do_not_create_uncited_sentences() -> None:
    # One real sentence with "e.g.", "Fig. 3", "p. 4" and "0.5": it must stay one.
    answer = "The AUC rose by 0.5 points, e.g. in Fig. 3 on p. 4 of the paper [1]."

    check = check_citations(answer, 1)

    assert check.status == "ok"
    assert len(check.sentences) == 1


# --- check_citations: not covered --------------------------------------------------


def test_not_covered_sentence_alone_is_not_covered() -> None:
    check = check_citations(NOT_COVERED_SENTENCE, 5)

    assert check.status == "not_covered"
    assert check.says_not_covered is True


def test_not_covered_match_ignores_case_and_spacing() -> None:
    check = check_citations("  the PROVIDED   papers do not\ncover this question. ", 5)

    assert check.status == "not_covered"


def test_not_covered_with_bold_markdown() -> None:
    check = check_citations(f"**{NOT_COVERED_SENTENCE}**", 5)

    assert check.status == "not_covered"


def test_not_covered_with_unmarked_extra_text_is_still_not_covered() -> None:
    answer = f"{NOT_COVERED_SENTENCE} The papers are about imaging. They mention CT."

    assert check_citations(answer, 5).status == "not_covered"


def test_markers_on_the_not_covered_sentence_are_ignored() -> None:
    check = check_citations("The provided papers do not cover this question [9].", 3)

    assert check.status == "not_covered"
    assert check.bad_numbers == ()
    assert check.cited_numbers == ()


def test_not_covered_with_cited_claims_checks_the_rest() -> None:
    answer = f"{NOT_COVERED_SENTENCE}\n\nThe closest paper studies CT [2]."

    check = check_citations(answer, 3)

    assert check.status == "ok"
    assert check.says_not_covered is True
    assert check.cited_numbers == (2,)


def test_not_covered_with_a_bad_marker_in_the_rest_is_bad() -> None:
    answer = f"{NOT_COVERED_SENTENCE}\n\nThe closest paper studies CT [7]."

    assert check_citations(answer, 3).status == "bad_marker"


def test_not_covered_with_an_uncited_paragraph_in_the_rest_is_uncited() -> None:
    answer = (
        f"{NOT_COVERED_SENTENCE}\n\nIt studies CT [1]. Other text follows."
        "\n\nMore. Text."
    )

    assert check_citations(answer, 3).status == "uncited_paragraph"


def test_not_covered_sentence_does_not_make_its_paragraph_uncited() -> None:
    answer = f"{NOT_COVERED_SENTENCE} [1]\n\nThe closest paper studies CT [1]."

    check = check_citations(answer, 3)

    assert check.status == "ok"
    assert check.uncited_paragraphs == ()


def test_not_covered_inside_a_longer_sentence_counts() -> None:
    answer = "Based on the evidence, the provided papers do not cover this question."

    assert check_citations(answer, 3).status == "not_covered"


def test_a_near_miss_of_the_sentence_is_not_not_covered() -> None:
    answer = "The provided papers do not fully cover this question."

    assert check_citations(answer, 3).status == "no_markers"


# --- support check (NLI) -------------------------------------------------------------

# Output order of the real models: contradiction, entailment, neutral.
_ENTAILED = [0.05, 0.90, 0.05]
_NEUTRAL = [0.10, 0.20, 0.70]
_CONTRADICTED = [0.80, 0.05, 0.15]
_CLOSE = [0.05, 0.50, 0.45]


class _FakeNli:
    """Stands in for a `CrossEncoder`: a table of (premise, hypothesis) -> row."""

    def __init__(
        self,
        table: dict[tuple[str, str], list[float]],
        *,
        logits: bool = False,
        id2label: dict[int, str] | None = None,
    ) -> None:
        self._table = table
        self._logits = logits
        self.calls: list[list[tuple[str, str]]] = []
        self.thread_ids: list[int] = []
        if id2label is not None:
            self.config = SimpleNamespace(id2label=id2label)

    def predict(self, pairs: Any, /) -> Any:
        self.calls.append(list(pairs))
        self.thread_ids.append(threading.get_ident())
        rows = [self._table.get(tuple(pair), _NEUTRAL) for pair in pairs]
        if self._logits:
            return [[math.log(v) + 3.0 for v in row] for row in rows]
        return rows


def _evidence(*texts: str) -> list[Citation]:
    return [
        Citation(title=f"Paper {i}", authors=[], year=2024, excerpt=text)
        for i, text in enumerate(texts, start=1)
    ]


def _checker(model: Any) -> SupportChecker:
    return SupportChecker("fake/nli", loader=lambda _name: model)


async def test_support_checker_labels_sentences_by_the_top_class() -> None:
    model = _FakeNli(
        {
            ("Chunk two text.", "Sentence A holds."): _ENTAILED,
            ("Chunk one text.", "Sentence B holds."): _NEUTRAL,
        }
    )

    result = await _checker(model).check(
        "Sentence A holds [2]. Sentence B holds [1].",
        _evidence("Chunk one text.", "Chunk two text."),
    )

    a, b = result.sentences
    assert (a.sentence, a.label, a.supported, a.best_chunk) == (
        "Sentence A holds.",
        "entailment",
        True,
        2,
    )
    assert (b.sentence, b.label, b.supported, b.best_chunk) == (
        "Sentence B holds.",
        "neutral",
        False,
        1,
    )
    assert result.unsupported == (b,)
    assert result.all_supported is False
    assert result.checked == 2
    assert result.model_name == "fake/nli"


async def test_markers_are_removed_from_the_hypotheses() -> None:
    model = _FakeNli({})

    await _checker(model).check(
        "The beam size is 3 [1]. The data is public [1, 2].",
        _evidence("One.", "Two."),
    )

    hypotheses = {hypothesis for _, hypothesis in model.calls[0]}
    assert hypotheses == {"The beam size is 3.", "The data is public."}


async def test_the_premise_is_the_cited_chunk_text() -> None:
    model = _FakeNli({})

    await _checker(model).check("Claim [2].", _evidence("zero", "the second chunk"))

    assert model.calls == [[("the second chunk", "Claim.")]]


async def test_all_supported_when_every_sentence_is_entailed() -> None:
    model = _FakeNli({("c", "One."): _ENTAILED, ("c", "Two."): _ENTAILED})

    result = await _checker(model).check("One [1]. Two [1].", _evidence("c"))

    assert result.all_supported is True
    assert result.unsupported == ()


async def test_a_contradiction_is_not_supported() -> None:
    model = _FakeNli({("c", "Claim."): _CONTRADICTED})

    result = await _checker(model).check("Claim [1].", _evidence("c"))

    assert result.sentences[0].label == "contradiction"
    assert result.all_supported is False


async def test_with_several_markers_the_best_entailing_chunk_decides() -> None:
    model = _FakeNli({("weak", "Claim."): _NEUTRAL, ("strong", "Claim."): _ENTAILED})

    result = await _checker(model).check("Claim [1, 2].", _evidence("weak", "strong"))

    (sentence,) = result.sentences
    assert sentence.best_chunk == 2
    assert sentence.supported
    assert sentence.entailment == pytest.approx(0.90)


async def test_the_gap_is_the_top_two_probability_difference() -> None:
    model = _FakeNli({("c", "Sure."): _ENTAILED, ("c", "Close."): _CLOSE})

    result = await _checker(model).check("Sure [1]. Close [1].", _evidence("c"))

    sure, close = result.sentences
    assert sure.gap == pytest.approx(0.90 - 0.05)
    assert close.gap == pytest.approx(0.05)
    assert not sure.is_close_call
    assert close.is_close_call
    assert result.close_calls == (close,)


async def test_logits_are_turned_into_probabilities() -> None:
    model = _FakeNli({("c", "Claim."): _ENTAILED}, logits=True)

    result = await _checker(model).check("Claim [1].", _evidence("c"))

    (sentence,) = result.sentences
    assert sentence.label == "entailment"
    assert 0.0 < sentence.entailment < 1.0
    assert 0.0 < sentence.gap < 1.0


async def test_the_label_order_comes_from_the_model_config() -> None:
    # entailment first here, unlike the default order
    model = _FakeNli(
        {("c", "Claim."): [0.9, 0.05, 0.05]},
        id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
    )

    result = await _checker(model).check("Claim [1].", _evidence("c"))

    assert result.sentences[0].label == "entailment"


async def test_the_not_covered_sentence_and_uncited_sentences_are_skipped() -> None:
    model = _FakeNli({})
    answer = f"{NOT_COVERED_SENTENCE}\n\nNo marker here. Cited claim [1]."

    result = await _checker(model).check(answer, _evidence("c"))

    assert [s.sentence for s in result.sentences] == ["Cited claim."]
    assert model.calls == [[("c", "Cited claim.")]]


async def test_all_pairs_go_to_the_model_in_one_batch() -> None:
    model = _FakeNli({})

    await _checker(model).check("A [1]. B [2]. C [1, 2].", _evidence("x", "y"))

    assert len(model.calls) == 1
    assert len(model.calls[0]) == 4


async def test_a_marker_outside_the_evidence_leaves_the_sentence_unsupported() -> None:
    model = _FakeNli({("c", "Fine."): _ENTAILED})

    result = await _checker(model).check("Fine [1]. Lost [9].", _evidence("c"))

    fine, lost = result.sentences
    assert fine.supported
    assert lost.label is None
    assert lost.best_chunk is None
    assert not lost.supported
    assert not lost.is_close_call
    assert result.all_supported is False


async def test_only_unreadable_sentences_do_not_load_the_model() -> None:
    loads: list[str] = []

    def loader(name: str) -> NliModel:
        loads.append(name)
        return _FakeNli({})

    checker = SupportChecker("fake/nli", loader=loader)

    result = await checker.check("Lost [9].", _evidence("c"))

    assert loads == []
    assert result.unsupported == result.sentences


async def test_an_empty_chunk_text_is_no_premise() -> None:
    model = _FakeNli({})

    result = await _checker(model).check("Claim [1].", _evidence("   "))

    assert model.calls == []
    assert result.sentences[0].label is None


async def test_an_empty_answer_checks_nothing() -> None:
    model = _FakeNli({})

    result = await _checker(model).check("", _evidence("c"))

    assert result.sentences == ()
    assert result.checked == 0
    assert result.all_supported is True  # nothing to check; the citation rule judges
    assert model.calls == []


async def test_an_answer_without_markers_checks_nothing() -> None:
    model = _FakeNli({})

    result = await _checker(model).check("A claim. Another claim.", _evidence("c"))

    assert result.checked == 0
    assert model.calls == []


async def test_no_citations_at_all() -> None:
    result = await _checker(_FakeNli({})).check("Claim [1].", [])

    assert [s.label for s in result.sentences] == [None]
    assert result.all_supported is False


async def test_the_model_loads_on_first_use_and_once() -> None:
    loads: list[str] = []

    def loader(name: str) -> NliModel:
        loads.append(name)
        return _FakeNli({})

    checker = SupportChecker("fake/nli", loader=loader)
    assert loads == []
    assert checker.is_loaded is False

    await checker.check("A [1].", _evidence("c"))
    await checker.check("B [1].", _evidence("c"))

    assert loads == ["fake/nli"]
    assert checker.is_loaded is True


async def test_scoring_runs_off_the_event_loop_thread() -> None:
    model = _FakeNli({})

    await _checker(model).check("A [1].", _evidence("c"))

    assert model.thread_ids[0] != threading.get_ident()


async def test_a_load_error_raises_support_check_error() -> None:
    def loader(name: str) -> NliModel:
        raise OSError("no network")

    checker = SupportChecker("fake/nli", loader=loader)

    with pytest.raises(SupportCheckError, match="could not be loaded") as caught:
        await checker.check("A [1].", _evidence("c"))

    assert isinstance(caught.value.__cause__, OSError)
    assert checker.is_loaded is False


async def test_a_load_error_is_remembered_then_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: list[str] = []
    clock = [1000.0]
    monkeypatch.setattr(grounding.time, "monotonic", lambda: clock[0])

    def loader(name: str) -> NliModel:
        attempts.append(name)
        if len(attempts) == 1:
            raise OSError("no network")
        return _FakeNli({})

    checker = SupportChecker("fake/nli", loader=loader)
    with pytest.raises(SupportCheckError):
        await checker.check("A [1].", _evidence("c"))
    with pytest.raises(SupportCheckError):  # inside the window: no new attempt
        await checker.check("A [1].", _evidence("c"))
    assert len(attempts) == 1

    clock[0] += SUPPORT_RETRY_SECONDS + 1
    result = await checker.check("A [1].", _evidence("c"))

    assert len(attempts) == 2
    assert result.checked == 1


async def test_a_predict_error_raises_support_check_error() -> None:
    class Broken:
        def predict(self, pairs: Any, /) -> Any:
            raise RuntimeError("out of memory")

    with pytest.raises(SupportCheckError, match="could not score") as caught:
        await _checker(Broken()).check("A [1].", _evidence("c"))

    assert isinstance(caught.value.__cause__, RuntimeError)


async def test_a_malformed_model_output_raises_support_check_error() -> None:
    class WrongShape:
        def predict(self, pairs: Any, /) -> Any:
            return [[0.5, 0.5] for _ in pairs]  # two classes, not three

    class WrongCount:
        def predict(self, pairs: Any, /) -> Any:
            return [_ENTAILED]  # one row for two pairs

    for model in (WrongShape(), WrongCount()):
        with pytest.raises(SupportCheckError, match="could not score"):
            await _checker(model).check("A [1]. B [1].", _evidence("c"))


def test_the_shared_checker_is_one_unloaded_instance() -> None:
    first = get_support_checker()

    assert get_support_checker() is first
    assert first.is_loaded is False
    reset_support_checker()
    assert get_support_checker() is not first


def test_the_default_loader_is_blocked_by_the_module_fixture() -> None:
    checker = SupportChecker("any/model")

    with pytest.raises(SupportCheckError):
        checker._ensure_model()  # the fixture's loader raises AssertionError
