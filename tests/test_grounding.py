import pytest

from app.workflow.grounding import (
    CITATION_STATUSES,
    GROUNDING_STATUSES,
    NOT_COVERED_SENTENCE,
    check_citations,
    extract_markers,
    split_sentences,
    strip_markers,
)

# --- constants ---------------------------------------------------------------------


def test_not_covered_sentence_is_the_fixed_text() -> None:
    assert NOT_COVERED_SENTENCE == "The provided papers do not cover this question."


def test_citation_statuses_are_part_of_the_grounding_values() -> None:
    assert set(CITATION_STATUSES) < set(GROUNDING_STATUSES)
    assert set(GROUNDING_STATUSES) - set(CITATION_STATUSES) == {
        "no_evidence",
        "unsupported",
        "error",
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
