"""Citation rule for generated answers (Phase 11).

A pure, cheap check of the `[n]` markers in an answer. It does not read the evidence
text: it only asks whether the answer cites at all, whether every cited number names
an evidence item the model was shown, and whether any multi-sentence paragraph is left
without a marker. Whether a cited chunk really supports a sentence is a different
question (the support check, ADR-0029 if adopted).
"""

import re
from dataclasses import dataclass
from typing import Literal, get_args

# The one sentence the prompt asks the model to write when the papers do not cover the
# question. The citation rule, the eval and the UI all match on it.
NOT_COVERED_SENTENCE = "The provided papers do not cover this question."

# Citation-rule outcomes (this module) ...
CitationStatus = Literal[
    "ok", "not_covered", "no_markers", "bad_marker", "uncited_paragraph"
]
# ... and every value of the `grounding` debug field. The rest are set elsewhere:
# `no_evidence` (no citations, no LLM call), `unsupported` (support check, only if
# adopted) and `error` (generation failed).
GroundingStatus = Literal[
    "ok",
    "not_covered",
    "no_markers",
    "bad_marker",
    "uncited_paragraph",
    "no_evidence",
    "unsupported",
    "error",
]
CITATION_STATUSES: tuple[str, ...] = get_args(CitationStatus)
GROUNDING_STATUSES: tuple[str, ...] = get_args(GroundingStatus)

# One bracket with numbers, ranges and commas: [1] [1, 3] [1-2] [1, 3-4]. Adjacent
# brackets ([1][3]) are two matches. Brackets without digits ([sic]) are not markers.
_NUMBER = r"\d+(?:\s*[-\u2013]\s*\d+)?"
_MARKER = re.compile(rf"\[\s*({_NUMBER}(?:\s*,\s*{_NUMBER})*)\s*\]")
_TRAILING_MARKERS = re.compile(rf"(?:\s*\[\s*{_NUMBER}(?:\s*,\s*{_NUMBER})*\s*\])+")
_MAX_RANGE = 1000  # a range wider than this is kept as its two ends, not expanded

_SENTENCE_END = re.compile(r"[.!?]+[\"\u201d')]*")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+•]|\d{1,3}[.)])\s+")
_HEADING = re.compile(r"^\s*#{1,6}\s")
# Words whose final period does not end a sentence ("Fig. 3", "p. 4", "e.g. ...").
# "etc" and "al" are left out on purpose: they often do end a sentence, and "et al."
# before a lowercase word is already kept together by the lowercase rule.
_ABBREVIATIONS = frozenset(
    {
        "e.g", "i.e", "fig", "figs", "eq", "eqs", "vs", "cf", "approx", "no", "nos",
        "p", "pp", "ca", "dr", "mr", "mrs", "ms", "prof", "sec", "ref", "refs",
        "tab", "st", "inc",
    }
)  # fmt: skip


@dataclass(frozen=True)
class CitedSentence:
    """One sentence of the answer and the evidence numbers it cites."""

    text: str  # as written, markers included
    cited: tuple[int, ...]  # distinct, in order of first appearance
    paragraph: int  # index of its paragraph in the answer
    is_not_covered: bool  # it contains the fixed "not covered" sentence

    @property
    def claim(self) -> str:
        """The sentence without its markers (the hypothesis for a support check)."""
        return strip_markers(self.text)


@dataclass(frozen=True)
class CitationCheck:
    status: CitationStatus
    sentences: tuple[CitedSentence, ...]
    cited_numbers: tuple[
        int, ...
    ]  # distinct and sorted; the not-covered sentence excluded
    bad_numbers: tuple[int, ...]  # cited numbers outside 1..evidence_count
    uncited_paragraphs: tuple[
        int, ...
    ]  # paragraph indexes with several sentences, no marker
    says_not_covered: bool  # the fixed sentence appears (also when status is `ok`)


def strip_markers(text: str) -> str:
    """Remove `[n]` markers and tidy the spaces they leave."""
    without = _MARKER.sub(" ", text)
    without = re.sub(r"\s+", " ", without).strip()
    return re.sub(r"\s+([.,;:!?])", r"\1", without)


def _numbers_in(group: str) -> list[int]:
    numbers: list[int] = []
    for part in group.split(","):
        bounds = [int(n) for n in re.split(r"[-\u2013]", part.strip())]
        if len(bounds) == 2:
            start, end = bounds
            if start <= end and end - start <= _MAX_RANGE:
                numbers.extend(range(start, end + 1))
            else:
                numbers.extend(bounds)  # reversed or absurd: keep the ends, flag later
        else:
            numbers.append(bounds[0])
    return numbers


def extract_markers(text: str) -> tuple[int, ...]:
    """Cited numbers in `text`: distinct, in order of first appearance."""
    seen: dict[int, None] = {}
    for match in _MARKER.finditer(text):
        for number in _numbers_in(match.group(1)):
            seen.setdefault(number)
    return tuple(seen)


def _is_abbreviation(text: str, period_at: int) -> bool:
    words = text[:period_at].split()
    if not words:
        return False
    word = words[-1].lstrip("(\"'“[").lower()
    return word in _ABBREVIATIONS or bool(re.fullmatch(r"[a-z]", word))  # "J. Smith"


def split_sentences(text: str) -> list[str]:
    """Split text into sentences. Small and honest, not a language model.

    A boundary is `.`, `!` or `?` (with closing quotes or brackets, and any markers
    that follow, attached to the sentence they end), then whitespace, then text that
    does not start with a lowercase letter. Known limit: a sentence that ends in a
    single capital letter ("... model A. The next ...") is not split, because it looks
    like an initial ("J. Smith").
    """
    text = re.sub(r"\s+", " ", text).strip()
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.end()
        trailing = _TRAILING_MARKERS.match(text, end)
        end_with_markers = trailing.end() if trailing else end
        rest = text[end_with_markers:]
        if not rest.startswith(" "):
            continue  # "0.5", "e.g", or the end of the text
        if rest.lstrip()[0].islower():
            continue
        ends_in_bare_period = match.group().rstrip("\"\u201d')") == "."
        if ends_in_bare_period and _is_abbreviation(text, match.start()):
            continue
        sentences.append(text[start:end_with_markers].strip())
        start = end_with_markers
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _paragraphs(answer: str) -> list[list[str]]:
    """Paragraphs as lists of sentences. Headings are dropped; each list item starts
    a new sentence run, so a bullet is never glued to the one before it."""
    paragraphs: list[list[str]] = []
    for block in _PARAGRAPH_BREAK.split(answer):
        runs: list[str] = []
        for line in block.splitlines():
            if _HEADING.match(line):
                continue
            if _LIST_ITEM.match(line):
                runs.append(_LIST_ITEM.sub("", line, count=1))
            elif runs and line.strip():
                runs[-1] += " " + line.strip()
            elif line.strip():
                runs.append(line.strip())
        sentences = [s for run in runs for s in split_sentences(run)]
        if sentences:
            paragraphs.append(sentences)
    return paragraphs


def _normalised(text: str) -> str:
    return re.sub(r"\s+", " ", strip_markers(text).replace("*", "")).strip().lower()


_NOT_COVERED_NORMALISED = _normalised(NOT_COVERED_SENTENCE)


def check_citations(answer: str, evidence_count: int) -> CitationCheck:
    """Check the `[n]` markers of an answer against `evidence_count` evidence items.

    Order of the verdict:
    1. No marker anywhere: `not_covered` if the fixed sentence is present, else
       `no_markers` (an empty answer is `no_markers` too).
    2. The not-covered sentence is ignored from here on. If nothing else is left,
       `not_covered`.
    3. A cited number outside 1..evidence_count: `bad_marker`.
    4. A paragraph of more than one sentence with no marker: `uncited_paragraph`
       (a one-sentence paragraph or bullet without a marker is allowed).
    5. Otherwise `ok`. An answer that mixes the fixed sentence with cited claims is
       `ok` with `says_not_covered` set; the caller decides what that means.
    """
    sentences: list[CitedSentence] = []
    for index, paragraph in enumerate(_paragraphs(answer)):
        for text in paragraph:
            sentences.append(
                CitedSentence(
                    text=text,
                    cited=extract_markers(text),
                    paragraph=index,
                    is_not_covered=_NOT_COVERED_NORMALISED in _normalised(text),
                )
            )
    says_not_covered = any(s.is_not_covered for s in sentences)
    considered = [s for s in sentences if not s.is_not_covered]
    cited = tuple(sorted({n for s in considered for n in s.cited}))

    def result(
        status: CitationStatus,
        bad: tuple[int, ...] = (),
        uncited: tuple[int, ...] = (),
    ) -> CitationCheck:
        return CitationCheck(
            status=status,
            sentences=tuple(sentences),
            cited_numbers=cited,
            bad_numbers=bad,
            uncited_paragraphs=uncited,
            says_not_covered=says_not_covered,
        )

    if not any(s.cited for s in sentences):
        return result("not_covered" if says_not_covered else "no_markers")
    if not considered:
        return result("not_covered")
    if not cited:
        return result("no_markers")

    bad = tuple(n for n in cited if not 1 <= n <= evidence_count)
    if bad:
        return result("bad_marker", bad=bad)

    uncited = tuple(
        paragraph
        for paragraph in sorted({s.paragraph for s in considered})
        if len([s for s in considered if s.paragraph == paragraph]) > 1
        and not any(s.cited for s in considered if s.paragraph == paragraph)
    )
    if uncited:
        return result("uncited_paragraph", uncited=uncited)
    return result("ok")
