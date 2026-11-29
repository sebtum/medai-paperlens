"""OCC-RAG answer format: prompt, output parser, streaming splitter, reference markers.

OCC-RAG-0.6B (Phase 11) is a small model that writes a reasoning trace first, then one
status word (`ANSWERABLE` or `UNANSWERABLE`), then the answer. This module is the one
place the app and the generation eval share for it. It copies the scratch wrapper of
experiments 10c and 10d (`experiment-scripts/gen_native.py` and
`extract_occ_references.py`), so the measured behaviour carries over.

- `build_occ_prompt`: `<|query_start|>Q<|query_end|>`, then one `<|source_start|>`
  block per evidence item, after the same budget guard the other prompts use. It is
  sent as a plain `/api/generate` prompt: Ollama applies the model's own template.
- `parse_occ_output`: the answer is the text after the last status word.
  `UNANSWERABLE` (or a short refusal phrase) becomes the fixed not-covered sentence.
  No status word at all means the output hit the token cap: status `truncated`.
- References: the model does not write `[n]` markers. They are read from its source
  analysis with the strict rule (`extract_references`) and appended to the end of every
  paragraph of the answer, as `[1][3]`. No source found means no markers.
- `OccStreamSplitter`: splits a token stream into reasoning pieces and answer pieces at
  the first status word, also when the word arrives in two tokens.

The reasoning quotes paper text. It is returned to the caller and never logged or stored
here.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from app.models.query import Citation
from app.workflow.generate import (
    DEFAULT_EVIDENCE_BUDGET_TOKENS,
    GenerationPrompt,
    _evidence_item,
    _fit_evidence,
)
from app.workflow.grounding import NOT_COVERED_SENTENCE

OccStatus = Literal["answerable", "unanswerable", "truncated"]
StreamPart = Literal["reasoning", "answer"]

OCC_NUM_PREDICT = 1536
"""Output-token cap sent with every OCC call. The reasoning is long; without a cap a
looping model would never stop."""

OCC_TRUNCATED_ANSWER = "The model did not finish its answer."

OCC_REFERENCE_RULE_VERSION = "strict-1"
"""Name of the reference rule below. Change it whenever `extract_references` changes."""

OCC_MODEL_MARKER = "occ-rag"

# The layout, as templates: hashed into the run meta so a layout change is visible.
OCC_PROMPT_TEMPLATE = "<|query_start|>{question}<|query_end|>\n{sources}"
OCC_SOURCE_TEMPLATE = "<|source_start|><|source_id|>{number} {item}<|source_end|>\n"
OCC_WARMUP_PROMPT = OCC_PROMPT_TEMPLATE.format(
    question="Say ready.",
    sources=OCC_SOURCE_TEMPLATE.format(number=1, item="Ready."),
)


def is_occ_model(name: str) -> bool:
    """True for an OCC-RAG model name (`hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M`)."""
    return OCC_MODEL_MARKER in name.lower()


@dataclass(frozen=True)
class OccAnswer:
    """What came out of one OCC call.

    `answer` already carries the `[n]` markers. `references` are the evidence numbers
    (1-based) behind them, sorted. `reasoning` quotes paper text: keep it out of
    committed files and out of `final`.
    """

    status: OccStatus
    reasoning: str
    answer: str
    references: tuple[int, ...]


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_ITEM_NUMBER = re.compile(r"^\[\d+\] ")


def build_occ_prompt(
    question: str,
    citations: list[Citation],
    *,
    budget_tokens: int = DEFAULT_EVIDENCE_BUDGET_TOKENS,
) -> GenerationPrompt:
    """The OCC prompt; `evidence_count` is the number of sources the model sees."""
    items = _fit_evidence(
        [_evidence_item(i + 1, c) for i, c in enumerate(citations)], budget_tokens
    )
    sources = "".join(
        OCC_SOURCE_TEMPLATE.format(
            number=number, item=_ITEM_NUMBER.sub("", item, count=1)
        )
        for number, item in enumerate(items, start=1)
    )
    return GenerationPrompt(
        text=OCC_PROMPT_TEMPLATE.format(question=question, sources=sources),
        evidence_count=len(items),
    )


# ---------------------------------------------------------------------------
# Output parser
# ---------------------------------------------------------------------------

# Ollama does not print the special tokens, so the sections run together. OCC writes
# the status word, then the answer: the answer is the text after the last status word.
_STATUS = re.compile(r"(?<![A-Z])(UNANSWERABLE|ANSWERABLE)(?![A-Z])")
_SPECIAL_TOKEN = re.compile(r"<\|[a-z_]+\|>|<\|im_end\|>|<\|end_of_text\|>")
_REFUSAL = re.compile(
    r"not enough information|unanswerable|cannot be answered|does not contain|"
    r"do not contain",
    re.I,
)
_SHORT_REFUSAL_CHARS = 60
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


def _clean(text: str) -> str:
    return _SPECIAL_TOKEN.sub("", text).strip()


# Source-analysis lines: "- 1: ...", "- **1**: ...", a bare "1 ..." line, and number
# groups such as "2, 3", "2 & 3", "2-4", "2 to 4".
_REFERENCE_LINE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?(\d+(?:\s*(?:,|&|-|and|to)\s*\d+)*)(?:\*\*)?"
    r"\s*(?::\s*|\s+(?=[A-Za-z]))(.*)$"
)
# A line supports a source only if it shows evidence: a quote of at least 15
# characters, or a phrase like "directly answers" / "explicitly states" / "states:".
_SUPPORT_PHRASE = re.compile(
    r"(directly (?:answers?|provides?|addresses?|states?|supports?)|"
    r"explicitly (?:states?|provides?|says?|mentions?)|"
    r"contains the (?:answer|information|specific|exact)|states?:|\"[^\"]{15,}\")",
    re.I,
)


def _numbers(group: str) -> list[int]:
    """`2, 3` -> [2, 3]; `2-4` or `2 to 4` -> [2, 3, 4]."""
    found: list[int] = []
    for match in re.finditer(r"(\d+)\s*(?:-|to)\s*(\d+)", group):
        found += range(int(match.group(1)), int(match.group(2)) + 1)
    rest = re.sub(r"(\d+)\s*(?:-|to)\s*(\d+)", "", group)
    found += [int(n) for n in re.findall(r"\d+", rest)]
    return sorted(set(found))


def extract_references(reasoning: str, evidence_count: int) -> tuple[int, ...]:
    """Evidence numbers the model's source analysis supports (the strict rule).

    A numbered line counts only if it matches `_SUPPORT_PHRASE`; every other numbered
    line rejects its sources, and a rejected source is dropped even if another line
    supports it. Numbers outside 1..evidence_count are dropped.
    """
    supported: set[int] = set()
    rejected: set[int] = set()
    for line in reasoning.splitlines():
        match = _REFERENCE_LINE.match(line)
        if not match:
            continue
        numbers = _numbers(match.group(1))
        (supported if _SUPPORT_PHRASE.search(match.group(2)) else rejected).update(
            numbers
        )
    return tuple(n for n in sorted(supported - rejected) if 1 <= n <= evidence_count)


def add_markers(answer: str, references: Iterable[int]) -> str:
    """Append `[a][b]` to the end of every paragraph; no references, no change."""
    numbers = sorted(set(references))
    if not numbers:
        return answer
    markers = "".join(f"[{n}]" for n in numbers)
    paragraphs = [p.strip() for p in _PARAGRAPH_BREAK.split(answer)]
    return "\n\n".join(f"{p} {markers}" for p in paragraphs if p)


def _is_short_refusal(answer: str) -> bool:
    return len(answer) < _SHORT_REFUSAL_CHARS and bool(_REFUSAL.search(answer))


def parse_occ_output(raw: str, evidence_count: int) -> OccAnswer:
    """Read the raw text of one OCC call (reasoning, status word, answer)."""
    found = list(_STATUS.finditer(raw))
    if not found:
        return OccAnswer("truncated", _clean(raw), OCC_TRUNCATED_ANSWER, ())
    last = found[-1]
    reasoning = _clean(raw[: last.start()])
    body = _clean(raw[last.end() :])
    if last.group(1) == "UNANSWERABLE":
        return OccAnswer("unanswerable", reasoning, NOT_COVERED_SENTENCE, ())
    if not body:  # the cap was hit right after the status word
        return OccAnswer("truncated", reasoning, OCC_TRUNCATED_ANSWER, ())
    if _is_short_refusal(body):
        return OccAnswer("answerable", reasoning, NOT_COVERED_SENTENCE, ())
    references = extract_references(reasoning, evidence_count)
    return OccAnswer("answerable", reasoning, add_markers(body, references), references)


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

_STATUS_WORDS = ("UNANSWERABLE", "ANSWERABLE")


def _status_prefix_length(text: str) -> int:
    """Length of the longest tail of `text` that could be the start of a status word."""
    longest = 0
    for word in _STATUS_WORDS:
        for size in range(min(len(word), len(text)), longest, -1):
            if word.startswith(text[-size:]):
                longest = size
                break
    return longest


class OccStreamSplitter:
    """Labels streamed tokens as reasoning or answer; the first status word switches.

    `feed` returns `(label, text)` pieces; text that might be the start of a status
    word is held back until the next token decides. `flush` returns what is left when
    the stream ends. The status word itself is not part of any piece. The final answer
    always comes from `parse_occ_output` over the whole text, not from these pieces.
    """

    def __init__(self) -> None:
        self._switched = False
        self._held = ""
        self._previous = ""  # last character already handed out (for the look-behind)
        self._leading_space = True  # still skipping blanks before the answer starts

    def _reasoning(self, text: str) -> list[tuple[StreamPart, str]]:
        if not text:
            return []
        self._previous = text[-1]
        return [("reasoning", text)]

    def _answer(self, text: str) -> list[tuple[StreamPart, str]]:
        if self._leading_space:
            text = text.lstrip()
        if not text:
            return []
        self._leading_space = False
        return [("answer", text)]

    def _find_status(self, text: str) -> tuple[int, int] | None:
        """Start and end of the first status word in `text` (text coordinates)."""
        offset = len(self._previous)  # the look-behind needs the character before
        match = _STATUS.search(self._previous + text)
        if match is None:
            return None
        return max(match.start() - offset, 0), match.end() - offset

    def feed(self, token: str) -> list[tuple[StreamPart, str]]:
        if self._switched:
            return self._answer(token)
        text = self._held + token
        found = self._find_status(text)
        if found is not None and found[1] < len(text):
            # Decided: the next character is not a letter, so the word is complete.
            self._switched = True
            self._held = ""
            return self._reasoning(text[: found[0]]) + self._answer(text[found[1] :])
        # No decided status word. A word at the very end could still grow
        # ("ANSWERABLES"), so it is held with every other possible word start.
        keep = _status_prefix_length(text)
        if found is not None:
            keep = max(keep, len(text) - found[0])
        cut = len(text) - keep
        self._held = text[cut:]
        return self._reasoning(text[:cut])

    def flush(self) -> list[tuple[StreamPart, str]]:
        """What is left when the stream ends (a status word at the end is dropped)."""
        text, self._held = self._held, ""
        if self._switched or not text:
            return []
        found = self._find_status(text)
        if found is not None:
            self._switched = True
            return self._reasoning(text[: found[0]])
        return self._reasoning(text)


__all__ = [
    "OCC_NUM_PREDICT",
    "OCC_PROMPT_TEMPLATE",
    "OCC_REFERENCE_RULE_VERSION",
    "OCC_SOURCE_TEMPLATE",
    "OCC_TRUNCATED_ANSWER",
    "OCC_WARMUP_PROMPT",
    "OccAnswer",
    "OccStatus",
    "OccStreamSplitter",
    "add_markers",
    "build_occ_prompt",
    "extract_references",
    "is_occ_model",
    "parse_occ_output",
]
