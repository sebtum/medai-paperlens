"""Citation rule and support check for generated answers (Phase 11).

`check_citations` is a pure, cheap check of the `[n]` markers in an answer. It does not
read the evidence text: it only asks whether the answer cites at all, whether every
cited number names an evidence item the model was shown, and whether any
multi-sentence paragraph is left without a marker.

`SupportChecker` asks the different question: does the cited chunk really support the
sentence? It runs a natural language inference (NLI) model, which reads a premise (the
chunk) and a hypothesis (the sentence) and says "entailment" (the premise implies it),
"neutral" or "contradiction". The model loads on first use, never at import, and a
failure to load or to predict surfaces as `SupportCheckError` so the caller can fall
back. Only the generation eval uses it: the app did not adopt the support check, so
its grounding verdict is the citation rule's.
"""

import asyncio
import logging
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, get_args

import numpy as np

from app.models.query import Citation

logger = logging.getLogger(__name__)

# The one sentence the prompt asks the model to write when the papers do not cover the
# question. The citation rule, the eval and the UI all match on it.
NOT_COVERED_SENTENCE = "The provided papers do not cover this question."

# Citation-rule outcomes (this module) ...
CitationStatus = Literal[
    "ok", "not_covered", "no_markers", "bad_marker", "uncited_paragraph"
]
# ... and every value of the `grounding` debug field, as listed in
# contracts/query-stream-events.json. The rest are set elsewhere: `refused` (unsafe
# question), `no_evidence` (no citations, no LLM call), `truncated` (OCC did not finish
# its answer) and `error` (generation, the workflow or this check failed).
# `unsupported` belongs to the support check, which the app does not use.
GroundingStatus = Literal[
    "ok",
    "not_covered",
    "no_markers",
    "bad_marker",
    "uncited_paragraph",
    "no_evidence",
    "truncated",
    "unsupported",
    "error",
    "refused",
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


# --- support check (NLI) -------------------------------------------------------------

NliLabel = Literal["entailment", "neutral", "contradiction"]
NLI_LABELS: tuple[str, ...] = get_args(NliLabel)

SUPPORT_MODEL_MAX_LENGTH = 512
"""Token limit per (premise, hypothesis) pair. A longer pair is cut by the tokenizer."""

SUPPORT_MODEL_CANDIDATES: tuple[str, ...] = (
    "cross-encoder/nli-deberta-v3-xsmall",
    "cross-encoder/nli-deberta-v3-small",
)
"""The two NLI models of the Phase 11 spike (`gen-support-spike.md`)."""

DEFAULT_SUPPORT_MODEL = SUPPORT_MODEL_CANDIDATES[0]
"""Model used when none is named. Not an adoption: the owner picks the model at the
Phase 11 review."""

CLOSE_CALL_GAP = 0.1
"""A sentence whose two top class probabilities differ by less than this is a "close
call"."""

SUPPORT_RETRY_SECONDS = 60.0
"""How long a failed model load is remembered before the next call retries it."""

# Output order of the sentence-transformers NLI cross-encoders, used when the model
# does not carry an `id2label` map.
_FALLBACK_LABEL_ORDER: tuple[NliLabel, ...] = (
    "contradiction",
    "entailment",
    "neutral",
)


class SupportCheckError(RuntimeError):
    """The NLI model could not be loaded or could not score. The caller falls back."""


class NliModel(Protocol):
    """The part of a sentence-transformers `CrossEncoder` the checker uses."""

    def predict(self, pairs: Any, /) -> Any: ...


@dataclass(frozen=True)
class SentenceSupport:
    """The verdict for one cited sentence."""

    sentence: str  # the claim, markers removed (the hypothesis)
    cited: tuple[int, ...]  # evidence numbers the sentence cites, in order
    best_chunk: int | None  # the cited chunk that supports it best; None if unreadable
    label: NliLabel | None  # top NLI class for that pair; None if no premise was found
    entailment: float  # entailment probability for that pair (0.0 without a premise)
    gap: float  # top class probability minus the second (1.0 without a premise)

    @property
    def supported(self) -> bool:
        return self.label == "entailment"

    @property
    def is_close_call(self) -> bool:
        return self.label is not None and self.gap < CLOSE_CALL_GAP


@dataclass(frozen=True)
class SupportResult:
    sentences: tuple[SentenceSupport, ...]  # cited sentences only, in answer order
    model_name: str

    @property
    def unsupported(self) -> tuple[SentenceSupport, ...]:
        return tuple(s for s in self.sentences if not s.supported)

    @property
    def all_supported(self) -> bool:
        """True when no checked sentence is unsupported. An answer with no cited
        sentence has nothing to check, so this is True: the citation rule judges that
        case, and `checked` tells the two situations apart."""
        return not self.unsupported

    @property
    def checked(self) -> int:
        return len(self.sentences)

    @property
    def close_calls(self) -> tuple[SentenceSupport, ...]:
        return tuple(s for s in self.sentences if s.is_close_call)


@dataclass(frozen=True)
class _SentenceJob:
    sentence: str
    cited: tuple[int, ...]
    premises: tuple[tuple[int, str], ...]  # (evidence number, chunk text)


def _load_cross_encoder(model_name: str) -> NliModel:
    # Imported here so that importing this module never pulls in torch.
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, max_length=SUPPORT_MODEL_MAX_LENGTH)


def _label_names(model: NliModel) -> tuple[NliLabel, ...]:
    """Class names in the model's output order (`config.id2label`, else the default)."""
    id2label = getattr(getattr(model, "config", None), "id2label", None)
    if isinstance(id2label, dict) and len(id2label) == len(_FALLBACK_LABEL_ORDER):
        names = [str(id2label[i]).lower() for i in sorted(id2label)]
        if set(names) == set(NLI_LABELS):
            return _typed(names)
    return _FALLBACK_LABEL_ORDER


def _typed(names: list[str]) -> tuple[NliLabel, ...]:
    ordered: list[NliLabel] = []
    for name in names:
        if name == "entailment":
            ordered.append("entailment")
        elif name == "neutral":
            ordered.append("neutral")
        else:
            ordered.append("contradiction")
    return tuple(ordered)


def _probabilities(raw: Any, classes: int) -> np.ndarray:
    """Class probabilities from a model output of shape (pairs, classes).

    Rows that already sum to 1 inside 0..1 are kept; anything else is treated as logits
    and passed through a softmax.
    """
    scores = np.asarray(raw, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != classes:
        raise ValueError(
            f"expected an output of shape (pairs, {classes}), got {scores.shape}"
        )
    if (
        np.all(scores >= 0.0)
        and np.all(scores <= 1.0)
        and np.allclose(scores.sum(axis=1), 1.0, atol=1e-3)
    ):
        return scores
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return np.asarray(exp / exp.sum(axis=1, keepdims=True))


class SupportChecker:
    """Does the cited chunk support each cited sentence? (NLI, Phase 11)

    The model loads on the first `check()`, in a worker thread, never at import or at
    construction. A load or predict error raises `SupportCheckError`. A failed load is
    remembered for `SUPPORT_RETRY_SECONDS`, so a broken model is not retried on every
    request.

    For each cited sentence (the not-covered sentence and sentences without a marker
    are skipped):
    - hypothesis: the sentence with its `[n]` markers removed;
    - premise: the text of each cited chunk; with several markers the pair with the
      highest entailment probability decides;
    - label: the top class of that pair; "entailment" means supported.
    A sentence whose markers all point outside the evidence has no premise: it gets no
    label and counts as unsupported.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_SUPPORT_MODEL,
        *,
        loader: Callable[[str], NliModel] | None = None,
    ) -> None:
        self._model_name = model_name
        self._loader = loader
        self._model: NliModel | None = None
        self._failed: tuple[float, Exception] | None = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    async def check(self, answer: str, citations: Sequence[Citation]) -> SupportResult:
        """Check every cited sentence of `answer` against `citations` (from 1)."""
        jobs = _sentence_jobs(answer, citations)
        if not any(job.premises for job in jobs):
            return SupportResult(
                sentences=tuple(_unreadable(job) for job in jobs),
                model_name=self._model_name,
            )
        return await asyncio.to_thread(self._check_sync, jobs)

    def _ensure_model(self) -> NliModel:
        with self._lock:
            if self._model is not None:
                return self._model
            if self._failed is not None:
                when, error = self._failed
                if time.monotonic() - when < SUPPORT_RETRY_SECONDS:
                    raise SupportCheckError(
                        f"support model {self._model_name!r} could not be loaded"
                    ) from error
            try:
                self._model = (self._loader or _load_cross_encoder)(self._model_name)
            except Exception as exc:
                logger.exception(
                    "SupportChecker: could not load %r, the support check is skipped",
                    self._model_name,
                )
                self._failed = (time.monotonic(), exc)
                raise SupportCheckError(
                    f"support model {self._model_name!r} could not be loaded"
                ) from exc
            self._failed = None
            return self._model

    def _check_sync(self, jobs: list[_SentenceJob]) -> SupportResult:
        model = self._ensure_model()
        pairs: list[tuple[str, str]] = [
            (text, job.sentence) for job in jobs for _, text in job.premises
        ]
        try:
            names = _label_names(model)
            probabilities = _probabilities(model.predict(pairs), len(names))
            if len(probabilities) != len(pairs):
                raise ValueError(
                    f"expected {len(pairs)} predictions, got {len(probabilities)}"
                )
        except Exception as exc:
            logger.exception(
                "SupportChecker: prediction failed for %r", self._model_name
            )
            raise SupportCheckError(
                f"support model {self._model_name!r} could not score the sentences"
            ) from exc
        entailment_at = names.index("entailment")
        verdicts: list[SentenceSupport] = []
        row = 0
        for job in jobs:
            if not job.premises:
                verdicts.append(_unreadable(job))
                continue
            rows = probabilities[row : row + len(job.premises)]
            row += len(job.premises)
            best = int(np.argmax(rows[:, entailment_at]))
            probs = rows[best]
            top_two = np.sort(probs)[::-1][:2]
            verdicts.append(
                SentenceSupport(
                    sentence=job.sentence,
                    cited=job.cited,
                    best_chunk=job.premises[best][0],
                    label=names[int(np.argmax(probs))],
                    entailment=float(probs[entailment_at]),
                    gap=float(top_two[0] - top_two[1]),
                )
            )
        return SupportResult(sentences=tuple(verdicts), model_name=self._model_name)


def _sentence_jobs(answer: str, citations: Sequence[Citation]) -> list[_SentenceJob]:
    """One job per cited sentence: the hypothesis and its cited premises."""
    jobs: list[_SentenceJob] = []
    for sentence in check_citations(answer, len(citations)).sentences:
        if sentence.is_not_covered or not sentence.cited:
            continue
        premises = tuple(
            (n, citations[n - 1].excerpt)
            for n in sentence.cited
            if 1 <= n <= len(citations) and citations[n - 1].excerpt.strip()
        )
        jobs.append(_SentenceJob(sentence.claim, sentence.cited, premises))
    return jobs


def _unreadable(job: _SentenceJob) -> SentenceSupport:
    """The verdict for a sentence with no premise to read: not supported."""
    return SentenceSupport(job.sentence, job.cited, None, None, 0.0, 1.0)


_checker: SupportChecker | None = None
_checker_lock = threading.Lock()


def get_support_checker() -> SupportChecker:
    """Process-wide `SupportChecker` (the model still loads on its first use)."""
    global _checker
    with _checker_lock:
        if _checker is None:
            _checker = SupportChecker()
        return _checker


def reset_support_checker() -> None:
    """Forget the shared checker and its loaded model (tests)."""
    global _checker
    with _checker_lock:
        _checker = None
