"""Tests for the OCC answer format (app.workflow.occ_format).

All reasoning text below is invented. Real OCC reasoning quotes paper text and must
never be pasted into a test.
"""

import pytest

from app.models.query import Citation
from app.workflow.generate import DEFAULT_EVIDENCE_BUDGET_TOKENS
from app.workflow.grounding import NOT_COVERED_SENTENCE, check_citations
from app.workflow.occ_format import (
    OCC_NUM_PREDICT,
    OCC_REFERENCE_RULE_VERSION,
    OCC_TRUNCATED_ANSWER,
    OCC_WARMUP_PROMPT,
    OccStreamSplitter,
    add_markers,
    build_occ_prompt,
    extract_references,
    is_occ_model,
    parse_occ_output,
)

QUOTE = '"the beam size is set to three in all runs"'


def make_citation(index: int, *, section: str | None = "Methods", page: int | None = 4):
    return Citation(
        title=f"Invented paper {index}",
        authors=["Doe, Jane"],
        year=2024,
        doi=None,
        excerpt=f"Invented excerpt number {index}.",
        paper_id=f"paper{index}",
        section=section,
        page=page,
        chunk_index=index,
    )


def occ_raw(analysis: str, status: str = "ANSWERABLE", answer: str = "") -> str:
    """Query analysis, source analysis, a draft line, the status word, the answer."""
    return (
        "The question asks for a number.\n\n"
        f"{analysis}\n\n"
        "Draft: use the supported source.\n\n"
        f"{status}\n\n{answer}"
    )


SUPPORTED_1 = f"- 1: states: {QUOTE}\n- 2, 3: do not mention the beam size"


# ---------------------------------------------------------------------------
# Constants and model name
# ---------------------------------------------------------------------------


def test_constants_are_pinned() -> None:
    assert OCC_NUM_PREDICT == 1536
    assert OCC_TRUNCATED_ANSWER == "The model did not finish its answer."
    assert OCC_REFERENCE_RULE_VERSION


@pytest.mark.parametrize(
    "name",
    [
        "hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M",
        "OCC-RAG-1.7B",
        "occ-rag-0.6b",
    ],
)
def test_is_occ_model_true(name: str) -> None:
    assert is_occ_model(name)


@pytest.mark.parametrize("name", ["qwen3:0.6b", "gemini-3.5-flash-lite", "", "occ"])
def test_is_occ_model_false(name: str) -> None:
    assert not is_occ_model(name)


# ---------------------------------------------------------------------------
# S1.1 prompt
# ---------------------------------------------------------------------------


def test_prompt_numbers_the_evidence_like_the_v2_prompt() -> None:
    question = "What beam size does Gaze2Report use?"
    citations = [make_citation(i) for i in range(1, 6)]
    prompt = build_occ_prompt(question, citations)

    assert prompt.evidence_count == 5
    assert prompt.text.startswith(f"<|query_start|>{question}<|query_end|>\n")
    assert prompt.text.count("<|source_start|>") == 5
    assert prompt.text.count("<|source_end|>") == 5
    for number, citation in enumerate(citations, start=1):
        block = (
            f"<|source_start|><|source_id|>{number} {citation.title} — "
            f"{citation.section} (p. {citation.page})\n{citation.excerpt}"
            "<|source_end|>\n"
        )
        assert block in prompt.text
    # citation order is kept
    positions = [prompt.text.index(f"<|source_id|>{n} ") for n in range(1, 6)]
    assert positions == sorted(positions)
    # the v2 prompt's own "[n]" labels are not part of the OCC layout
    assert "[1]" not in prompt.text


def test_prompt_leaves_out_missing_section_and_page() -> None:
    prompt = build_occ_prompt("q?", [make_citation(1, section=None, page=None)])
    assert (
        "<|source_start|><|source_id|>1 Invented paper 1\nInvented excerpt number 1."
        "<|source_end|>\n"
    ) in prompt.text


def test_prompt_budget_guard_drops_whole_items_and_renumbers_nothing() -> None:
    citations = [make_citation(i) for i in range(1, 4)]
    prompt = build_occ_prompt("q?", citations, budget_tokens=1)
    assert prompt.evidence_count == 1  # the top item is always kept
    assert prompt.text.count("<|source_start|>") == 1
    assert "Invented paper 2" not in prompt.text
    assert DEFAULT_EVIDENCE_BUDGET_TOKENS == 4000


def test_warm_up_prompt_uses_the_occ_layout() -> None:
    assert OCC_WARMUP_PROMPT.startswith("<|query_start|>")
    assert "<|source_start|><|source_id|>1 " in OCC_WARMUP_PROMPT
    assert OCC_WARMUP_PROMPT.endswith("<|source_end|>\n")


# ---------------------------------------------------------------------------
# S1.2, S1.3 status word and answer
# ---------------------------------------------------------------------------


def test_answer_is_the_text_after_the_last_status_word() -> None:
    raw = occ_raw(SUPPORTED_1, "ANSWERABLE", "The beam size is 3.")
    parsed = parse_occ_output(raw, 5)
    assert parsed.status == "answerable"
    assert parsed.answer.startswith("The beam size is 3.")
    assert parsed.reasoning == raw[: raw.rindex("ANSWERABLE")].strip()
    assert "ANSWERABLE" not in parsed.reasoning
    assert "The beam size is 3." not in parsed.reasoning


def test_the_last_status_word_wins_over_an_earlier_one() -> None:
    raw = "I wonder if this is ANSWERABLE or not.\n\nUNANSWERABLE\n\nIgnored text."
    assert parse_occ_output(raw, 5).status == "unanswerable"
    raw = "Maybe UNANSWERABLE?\n\nANSWERABLE\n\nIt is 3."
    parsed = parse_occ_output(raw, 5)
    assert parsed.status == "answerable"
    assert parsed.answer == "It is 3."


def test_unanswerable_becomes_the_not_covered_sentence() -> None:
    raw = occ_raw(SUPPORTED_1, "UNANSWERABLE", "Some text the model wrote anyway.")
    parsed = parse_occ_output(raw, 5)
    assert parsed.status == "unanswerable"
    assert parsed.answer == "The provided papers do not cover this question."
    assert parsed.answer == NOT_COVERED_SENTENCE
    assert parsed.references == ()
    assert check_citations(parsed.answer, 5).status == "not_covered"


@pytest.mark.parametrize(
    "refusal",
    [
        "There is not enough information.",
        "This cannot be answered from the sources.",
        "The sources do not contain this.",
    ],
)
def test_a_short_refusal_phrase_becomes_not_covered(refusal: str) -> None:
    parsed = parse_occ_output(occ_raw(SUPPORTED_1, "ANSWERABLE", refusal), 5)
    assert parsed.answer == NOT_COVERED_SENTENCE
    assert parsed.references == ()
    assert check_citations(parsed.answer, 5).status == "not_covered"


def test_a_long_answer_that_mentions_a_refusal_phrase_is_kept() -> None:
    answer = (
        "The paper reports a beam size of three and also notes that the appendix "
        "does not contain a table of the search settings."
    )
    parsed = parse_occ_output(occ_raw(SUPPORTED_1, "ANSWERABLE", answer), 5)
    assert parsed.answer.startswith("The paper reports a beam size of three")


def test_stray_special_tokens_are_removed() -> None:
    raw = occ_raw(SUPPORTED_1, "ANSWERABLE", "The beam size is 3.<|im_end|>")
    assert parse_occ_output(raw, 5).answer.startswith("The beam size is 3.")
    assert "<|im_end|>" not in parse_occ_output(raw, 5).answer


# ---------------------------------------------------------------------------
# S1.4 - S1.6 references and markers
# ---------------------------------------------------------------------------


def test_strict_references_become_markers_at_the_end_of_each_paragraph() -> None:
    answer = "The beam size is 3.\n\nIt is the same in all runs."
    parsed = parse_occ_output(occ_raw(SUPPORTED_1, "ANSWERABLE", answer), 5)
    assert parsed.references == (1,)
    paragraphs = parsed.answer.split("\n\n")
    assert len(paragraphs) == 2
    assert all(p.endswith("[1]") for p in paragraphs)
    assert check_citations(parsed.answer, 5).status == "ok"


def test_several_references_are_sorted_and_grouped() -> None:
    analysis = (
        f"- 3: states: {QUOTE}\n"
        "- 1: directly answers the question\n"
        "- 2, 4, 5: are about something else"
    )
    parsed = parse_occ_output(occ_raw(analysis, "ANSWERABLE", "It is three."), 5)
    assert parsed.references == (1, 3)
    assert parsed.answer == "It is three. [1][3]"
    assert check_citations(parsed.answer, 5).status == "ok"


def test_no_strict_reference_means_no_markers() -> None:
    analysis = "- 1: discusses beam search in general\n- 2: mentions a short quote only"
    parsed = parse_occ_output(occ_raw(analysis, "ANSWERABLE", "It is three."), 5)
    assert parsed.references == ()
    assert parsed.answer == "It is three."
    assert "[" not in parsed.answer
    assert check_citations(parsed.answer, 5).status == "no_markers"


def test_a_short_quote_does_not_count_as_a_strict_reference() -> None:
    analysis = '- 1: contains the words "beam size" somewhere'
    assert extract_references(analysis, 5) == ()


def test_a_reference_outside_the_evidence_is_dropped() -> None:
    analysis = f"- 7: states: {QUOTE}\n- 1: states: {QUOTE}"
    parsed = parse_occ_output(occ_raw(analysis, "ANSWERABLE", "It is three."), 5)
    assert 7 not in parsed.references
    assert parsed.references == (1,)
    assert parse_occ_output(
        occ_raw(analysis, "ANSWERABLE", "It is three."), 1
    ).references == (1,)
    only_seven = parse_occ_output(
        occ_raw(f"- 7: states: {QUOTE}", "ANSWERABLE", "It is three."), 5
    )
    assert only_seven.references == ()
    assert "[" not in only_seven.answer


def test_a_source_rejected_by_another_line_is_dropped() -> None:
    analysis = f"- 1: states: {QUOTE}\n- 1, 2: do not answer the question"
    assert extract_references(analysis, 5) == ()


@pytest.mark.parametrize(
    "line",
    [
        f"- 2: states: {QUOTE}",
        f"- **2**: states: {QUOTE}",
        f"* 2: states: {QUOTE}",
        f"2: states: {QUOTE}",
        "2 explicitly states that the value is three",
        "- 2: directly answers the question",
    ],
)
def test_the_line_layouts_of_the_source_analysis(line: str) -> None:
    assert extract_references(line, 5) == (2,)


@pytest.mark.parametrize(
    ("group", "expected"),
    [
        ("2-4", (2, 3, 4)),
        ("2 to 4", (2, 3, 4)),
        ("2, 4", (2, 4)),
        ("2 & 3", (2, 3)),
        ("2 and 3", (2, 3)),
        ("1, 3-4", (1, 3, 4)),
    ],
)
def test_number_groups_and_ranges(group: str, expected: tuple[int, ...]) -> None:
    assert extract_references(f"- {group}: states: {QUOTE}", 5) == expected


def test_a_range_can_reject_sources_too() -> None:
    analysis = f"- 1: states: {QUOTE}\n- 2-4: do not mention it"
    assert extract_references(analysis, 5) == (1,)


def test_answer_text_after_the_status_word_is_not_read_as_source_lines() -> None:
    # A numbered answer line must not be taken for a source line.
    answer = f"1 explicitly states that {QUOTE} in every case."
    parsed = parse_occ_output(
        occ_raw("- 2: do not mention it", "ANSWERABLE", answer), 5
    )
    assert parsed.references == ()


def test_add_markers_without_references_changes_nothing() -> None:
    assert add_markers("Text.\n\nMore text.", ()) == "Text.\n\nMore text."
    assert (
        add_markers("Text.\n\n\n\nMore.", [2, 1, 2]) == "Text. [1][2]\n\nMore. [1][2]"
    )


# ---------------------------------------------------------------------------
# S1.7 truncated
# ---------------------------------------------------------------------------


def test_output_without_a_status_word_is_truncated() -> None:
    parsed = parse_occ_output("The model kept reasoning about the sources and", 5)
    assert parsed.status == "truncated"
    assert parsed.answer == "The model did not finish its answer."
    assert parsed.references == ()
    assert parsed.reasoning.startswith("The model kept reasoning")


def test_lowercase_or_embedded_status_words_are_not_status_words() -> None:
    assert parse_occ_output("this is answerable maybe", 5).status == "truncated"
    assert parse_occ_output("NOTANSWERABLEATALL", 5).status == "truncated"
    assert parse_occ_output("", 5).status == "truncated"


def test_a_status_word_with_no_answer_after_it_is_truncated() -> None:
    parsed = parse_occ_output(occ_raw(SUPPORTED_1, "ANSWERABLE", ""), 5)
    assert parsed.status == "truncated"
    assert parsed.answer == OCC_TRUNCATED_ANSWER


# ---------------------------------------------------------------------------
# S1.8 stream splitter
# ---------------------------------------------------------------------------


def run_splitter(tokens: list[str]) -> list[tuple[str, str]]:
    splitter = OccStreamSplitter()
    pieces: list[tuple[str, str]] = []
    for token in tokens:
        pieces += splitter.feed(token)
    pieces += splitter.flush()
    return pieces


def joined(pieces: list[tuple[str, str]], label: str) -> str:
    return "".join(text for kind, text in pieces if kind == label)


def test_the_splitter_switches_at_a_status_word_split_across_tokens() -> None:
    pieces = run_splitter(["...reasoning UNANS", "WERABLE", " rest"])
    assert joined(pieces, "reasoning") == "...reasoning "
    assert joined(pieces, "answer") == "rest"
    # no piece before the status word is labelled answer, none after it reasoning
    labels = [kind for kind, _ in pieces]
    assert labels == sorted(labels, key=lambda kind: kind == "answer")
    assert all("UNANSWERABLE" not in text for _, text in pieces)


def test_the_splitter_with_a_status_word_in_one_token() -> None:
    pieces = run_splitter(
        ["Reasoning here.\n\n", "ANSWERABLE", "\n\nThe answer", " is 3."]
    )
    assert joined(pieces, "reasoning") == "Reasoning here.\n\n"
    assert joined(pieces, "answer") == "The answer is 3."


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7])
@pytest.mark.parametrize("status", ["ANSWERABLE", "UNANSWERABLE"])
def test_the_splitter_gives_the_same_result_for_any_token_size(
    size: int, status: str
) -> None:
    analysis = "Some analysis, the A and N letters.\n\n- 1: nothing.\n\n"
    raw = f"{analysis}{status}\n\nThe answer."
    pieces = run_splitter([raw[i : i + size] for i in range(0, len(raw), size)])
    assert joined(pieces, "reasoning") == raw[: raw.index(status)]
    assert joined(pieces, "answer") == "The answer."
    labels = [kind for kind, _ in pieces]
    assert labels == sorted(labels, key=lambda kind: kind == "answer")


def test_the_splitter_streams_reasoning_without_waiting_for_the_end() -> None:
    splitter = OccStreamSplitter()
    first = splitter.feed("A longer piece of reasoning text ")
    assert first == [("reasoning", "A longer piece of reasoning text ")]


def test_the_splitter_holds_back_a_possible_status_word_start() -> None:
    splitter = OccStreamSplitter()
    assert splitter.feed("text AN") == [("reasoning", "text ")]
    # not a status word after all: the held letters are released
    assert splitter.feed("OTHER") == [("reasoning", "ANOTHER")]


def test_the_splitter_without_a_status_word_is_all_reasoning() -> None:
    pieces = run_splitter(["The model rambles ", "and hits the cap AN"])
    assert joined(pieces, "reasoning") == "The model rambles and hits the cap AN"
    assert joined(pieces, "answer") == ""


def test_a_status_word_at_the_very_end_of_the_stream_is_dropped() -> None:
    pieces = run_splitter(["Reasoning.\n\nUNANSWER", "ABLE"])
    assert joined(pieces, "reasoning") == "Reasoning.\n\n"
    assert joined(pieces, "answer") == ""


def test_the_splitter_agrees_with_the_parser_on_the_split() -> None:
    raw = occ_raw(SUPPORTED_1, "ANSWERABLE", "The beam size is 3.")
    pieces = run_splitter([raw[i : i + 4] for i in range(0, len(raw), 4)])
    parsed = parse_occ_output(raw, 5)
    assert joined(pieces, "reasoning").strip() == parsed.reasoning
    assert joined(pieces, "answer") == "The beam size is 3."
