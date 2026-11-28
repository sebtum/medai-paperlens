"""Measure the NLI support check on stored generation runs (Phase 11, T22).

For every answer of a run it runs the app's `SupportChecker` against the chunks the
generator saw (read from Qdrant by `(paper_id, chunk_index)`, held in memory) and the
citation rule, times both, and compares their yes/no verdicts with the stored judge
verdicts and with Claude's blind ratings. It calls no LLM. It decides nothing: the owner
decides whether the app adopts the check.

Three things the numbers depend on:

- The checker reads only sentences that carry a `[n]` marker. An answer with no such
  sentence has nothing to check, and `SupportResult.all_supported` is then True. Those
  answers are counted apart, and agreement is shown with and without them.
- The judge rubric counts markers grouped at the end of a paragraph for every sentence
  of it; the checker does not. `spread_grouped_markers` builds an extra variant in which
  the other sentences carry those markers too. It is a diagnostic, not the app's check.
- The judge gives one verdict per answer, never per sentence. Agreement on close calls
  is therefore measured on the answers that hold them.

As a control, one sentence copied word for word out of each cited chunk is
checked against that chunk, and against itself. A check that works should
accept both.

The report holds ids and numbers only: no answer sentence, no chunk text. The golden
set, the judge and Claude's ratings are LLM-made, not human-verified.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qdrant_client import AsyncQdrantClient

from app.evaluation.agreement import DEFAULT_RATINGS_PATH, KappaResult, cohen_kappa
from app.evaluation.gen_report import _kappa_cells, _table
from app.evaluation.generation import (
    DEFAULT_GEN_RUNS_DIR,
    AnswerRecord,
    _citation,
    _default_client,
    _default_git,
)
from app.evaluation.golden import QuestionType
from app.evaluation.judge import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGEMENTS_DIR,
    RULE_PASS_STATUSES,
    Rating,
    ScoredRun,
    load_ratings,
    load_scored_run,
)
from app.evaluation.runner import (
    DEFAULT_GOLDEN,
    EVAL_DIR,
    GitRunner,
    RunError,
    git_version,
)
from app.evaluation.target import fetch_chunk_payloads
from app.models.query import Citation
from app.workflow.grounding import (
    CLOSE_CALL_GAP,
    CitationCheck,
    CitedSentence,
    SupportChecker,
    SupportResult,
    check_citations,
    extract_markers,
    split_sentences,
)

DEFAULT_RATINGS_PATHS: tuple[Path, ...] = (
    DEFAULT_RATINGS_PATH,
    EVAL_DIR / "ratings" / "claude_occ.jsonl",
)

SUPPORT_CAVEAT = (
    "the golden question set, the judge (Gemini) and Claude's ratings are all "
    "LLM-made, "
    "not human-verified. This report holds ids and numbers only: no answer text and no "
    "paper text"
)

SHORT_SENTENCE_WORDS = 4
"""A checked sentence with fewer words (a bare number, a one-word reply) is counted
apart: the checker never sees the question, so such a sentence says little on its
own."""

CONTROL_WORDS = (8, 40)
"""A control sentence has this many words: an ordinary sentence, not a table
row."""

_WARMUP_ANSWER = "The warm-up sentence is ready [1]."
_WARMUP_CHUNK = "This is a warm-up sentence. It is ready."


# ---------------------------------------------------------------------------
# Which sentences the checker reads
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MarkerCoverage:
    """The sentences of one answer, by what the checker does with them."""

    sentences: int
    """Sentences other than the fixed not-covered sentence."""
    marked: int
    """Carry a marker of their own: the checker reads them."""
    grouped: int
    """No marker, in a paragraph whose only marked sentence is the last one. The judge
    rubric counts the end markers for them; the checker skips them."""
    other_unmarked: int
    """No marker, in a paragraph that has a marker before its last sentence."""
    no_marker_paragraph: int
    """No marker, in a paragraph without any marker."""
    not_covered: int
    """The fixed not-covered sentence (skipped by design)."""


def _paragraph_sentences(check: CitationCheck) -> list[list[CitedSentence]]:
    """The sentences the checker may read, grouped by paragraph."""
    paragraphs: dict[int, list[CitedSentence]] = {}
    for sentence in check.sentences:
        if not sentence.is_not_covered:
            paragraphs.setdefault(sentence.paragraph, []).append(sentence)
    return list(paragraphs.values())


def _is_grouped(paragraph: Sequence[CitedSentence]) -> bool:
    """Several sentences, and only the last one carries markers."""
    return (
        len(paragraph) > 1
        and bool(paragraph[-1].cited)
        and not any(s.cited for s in paragraph[:-1])
    )


def marker_coverage(check: CitationCheck) -> MarkerCoverage:
    marked = grouped = other = bare = total = 0
    for paragraph in _paragraph_sentences(check):
        with_marker = sum(bool(s.cited) for s in paragraph)
        total += len(paragraph)
        marked += with_marker
        if not with_marker:
            bare += len(paragraph)
        elif _is_grouped(paragraph):
            grouped += len(paragraph) - 1
        else:
            other += len(paragraph) - with_marker
    return MarkerCoverage(
        sentences=total,
        marked=marked,
        grouped=grouped,
        other_unmarked=other,
        no_marker_paragraph=bare,
        not_covered=sum(s.is_not_covered for s in check.sentences),
    )


def spread_grouped_markers(check: CitationCheck) -> str:
    """The answer with grouped end markers also written on the sentences before them.

    Only paragraphs where the last sentence alone is marked change. Every sentence
    becomes its own paragraph, so the checker splits it exactly as before. The fixed
    not-covered sentence is left out (the checker skips it anyway).
    """
    sentences: list[str] = []
    for paragraph in _paragraph_sentences(check):
        if _is_grouped(paragraph):
            markers = "".join(f"[{n}]" for n in paragraph[-1].cited)
            sentences.extend(f"{s.claim} {markers}" for s in paragraph[:-1])
            sentences.append(paragraph[-1].text)
        else:
            sentences.extend(s.text for s in paragraph)
    return "\n\n".join(sentences)


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SentenceOutcome:
    """One checked sentence, without its text."""

    supported: bool
    has_premise: bool
    close: bool
    close_with_entailment: bool
    """A close call in which "entailment" is one of the two close classes, so a small
    change could flip supported and not supported."""
    words: int
    """Words of the sentence without its markers."""
    label: str | None
    """The model's top class; None without a chunk to read."""

    @property
    def short(self) -> bool:
        return self.words < SHORT_SENTENCE_WORDS


def entailment_is_close(supported: bool, entailment: float, gap: float) -> bool:
    """For a close call: is "entailment" one of the two top classes?

    With three probabilities that sum to 1 and a top-two difference `gap`, the third
    class is never above (1 - gap) / 3 and the second never below it. So an unsupported
    sentence has entailment in second place exactly when it is above that value.
    """
    return supported or entailment > (1.0 - gap) / 3.0


@dataclass(frozen=True)
class CheckOutcome:
    """One pass of the checker over one answer."""

    sentences: tuple[SentenceOutcome, ...]
    pairs: int
    """(cited chunk, sentence) pairs the model scored."""
    elapsed_ms: float

    @property
    def checked(self) -> int:
        return len(self.sentences)

    @property
    def supported(self) -> int:
        return sum(s.supported for s in self.sentences)

    @property
    def all_supported(self) -> bool:
        """As `SupportResult.all_supported`: True when nothing was checked."""
        return all(s.supported for s in self.sentences)

    @property
    def close_calls(self) -> int:
        return sum(s.close for s in self.sentences)

    @property
    def has_short(self) -> bool:
        return any(s.short for s in self.sentences)


def check_outcome(
    result: SupportResult, evidence_count: int, elapsed_ms: float
) -> CheckOutcome:
    return CheckOutcome(
        sentences=tuple(
            SentenceOutcome(
                supported=s.supported,
                has_premise=s.label is not None,
                close=s.is_close_call,
                close_with_entailment=s.is_close_call
                and entailment_is_close(s.supported, s.entailment, s.gap),
                words=len(s.sentence.split()),
                label=s.label,
            )
            for s in result.sentences
        ),
        pairs=sum(
            1
            for s in result.sentences
            if s.label is not None
            for n in s.cited
            if 1 <= n <= evidence_count
        ),
        elapsed_ms=elapsed_ms,
    )


@dataclass(frozen=True)
class AnswerMeasure:
    """Everything the report knows about one answer."""

    id: str
    on_corpus: bool
    citation_status: str
    coverage: MarkerCoverage
    support: CheckOutcome
    spread: CheckOutcome
    rule_ms: float
    judge_faithful: bool
    judge_citations_correct: bool
    rating: Rating | None

    @property
    def rule_pass(self) -> bool:
        return self.citation_status in RULE_PASS_STATUSES

    @property
    def checked(self) -> bool:
        return self.support.checked > 0


@dataclass(frozen=True)
class RunMeasure:
    name: str
    generator: str
    subset_of: int | None
    """Number of answers in the whole run when only some were measured, else None."""
    answers: tuple[AnswerMeasure, ...]


@dataclass(frozen=True)
class CopyControl:
    """Sentences copied out of cited chunks, checked like an answer sentence."""

    chunks: int
    """Distinct chunks cited by a checked sentence."""
    tested: int
    """... of which held a sentence fit for the control."""
    supported_in_chunk: int
    contradicted_in_chunk: int
    supported_alone: int
    """Supported when the premise is the copied sentence itself."""


@dataclass(frozen=True)
class SupportReport:
    runs: tuple[RunMeasure, ...]
    model_name: str
    judge_model: str
    load_seconds: float
    git: str
    ratings_files: tuple[str, ...]
    note: str = ""
    control: CopyControl | None = None


@dataclass(frozen=True)
class SupportOptions:
    runs: tuple[str, ...]
    questions: tuple[str, ...] = ()
    golden_path: Path = DEFAULT_GOLDEN
    gen_runs_dir: Path = DEFAULT_GEN_RUNS_DIR
    judgements_dir: Path = DEFAULT_JUDGEMENTS_DIR
    judge_model: str = DEFAULT_JUDGE_MODEL
    ratings_paths: tuple[Path, ...] = DEFAULT_RATINGS_PATHS
    note: str = ""
    """Free text about the conditions of the measurement, copied into the report."""


@dataclass
class SupportServices:
    """Everything that touches the outside world, replaceable in tests."""

    client_factory: Callable[[], AsyncQdrantClient] = _default_client
    checker_factory: Callable[[], SupportChecker] = SupportChecker
    git: GitRunner = _default_git
    clock: Callable[[], float] = time.perf_counter


def _load_claude_ratings(paths: Sequence[Path]) -> dict[tuple[str, str], Rating]:
    ratings: dict[tuple[str, str], Rating] = {}
    for path in paths:
        if not path.is_file():
            raise RunError(f"ratings file not found: {path}")
        for rating in load_ratings(path):
            key = (rating.run, rating.id)
            if key in ratings:
                raise RunError(
                    f"{rating.run}/{rating.id} is rated in more than one ratings file"
                )
            ratings[key] = rating
    return ratings


def _selected(scored: ScoredRun, wanted: Sequence[str]) -> list[AnswerRecord]:
    answers = list(scored.run.questions)
    if not wanted:
        return answers
    unknown = [i for i in wanted if i not in {a.id for a in answers}]
    if unknown:
        raise RunError(f"run {scored.run.name!r} has no answer for: {unknown}")
    return [a for a in answers if a.id in set(wanted)]


async def _citations(
    scored: ScoredRun, answers: Sequence[AnswerRecord], client: AsyncQdrantClient
) -> dict[str, list[Citation]]:
    """The evidence of each answer, in marker order, read from the run's collection."""
    collection = scored.run.meta.get("retrieval", {}).get("collection")
    if not isinstance(collection, str) or not collection:
        raise RunError(f"run {scored.run.name!r} names no retrieval collection")
    refs = {ref for answer in answers for ref in answer.evidence}
    payloads = await fetch_chunk_payloads(client, collection, refs)
    absent = sorted(f"{p}:{i}" for p, i in refs if (p, i) not in payloads)
    if absent:
        raise RunError(
            f"chunks missing in collection {collection!r} (stale index?): "
            + ", ".join(absent)
        )
    # The checker reads only the chunk text, so no section fallback is needed.
    return {
        a.id: [_citation(ref, payloads[ref], "") for ref in a.evidence] for a in answers
    }


async def _timed_check(
    checker: SupportChecker,
    answer: str,
    citations: list[Citation],
    clock: Callable[[], float],
) -> CheckOutcome:
    started = clock()
    result = await checker.check(answer, citations)
    elapsed_ms = (clock() - started) * 1000.0
    return check_outcome(result, len(citations), elapsed_ms)


def copied_sentence(text: str) -> str | None:
    """The middle ordinary sentence of a chunk (no source numbers), or None."""
    low, high = CONTROL_WORDS
    fit = [
        s
        for s in split_sentences(text)
        if low <= len(s.split()) <= high and not extract_markers(s)
    ]
    return fit[len(fit) // 2] if fit else None


def _cited_chunks(
    answers: Sequence[AnswerRecord], citations: dict[str, list[Citation]]
) -> dict[tuple[str, int], Citation]:
    """The chunks that a checked sentence of these answers cites."""
    found: dict[tuple[str, int], Citation] = {}
    for answer in answers:
        evidence = citations[answer.id]
        for sentence in check_citations(answer.answer, len(evidence)).sentences:
            if sentence.is_not_covered:
                continue
            for number in sentence.cited:
                if 1 <= number <= len(evidence):
                    found[answer.evidence[number - 1]] = evidence[number - 1]
    return found


async def copy_control(
    checker: SupportChecker, chunks: dict[tuple[str, int], Citation]
) -> CopyControl:
    """Check one copied sentence per chunk against the chunk and against itself."""
    tested = in_chunk = contradicted = alone = 0
    for key in sorted(chunks):
        chunk = chunks[key]
        sentence = copied_sentence(chunk.excerpt)
        if sentence is None:
            continue
        claim = f"{sentence} [1]"
        found = (await checker.check(claim, [chunk])).sentences
        itself = chunk.model_copy(update={"excerpt": sentence})
        own = (await checker.check(claim, [itself])).sentences
        if len(found) != 1 or len(own) != 1:
            continue  # the checker reads it as a heading or as several sentences
        tested += 1
        in_chunk += found[0].supported
        contradicted += found[0].label == "contradiction"
        alone += own[0].supported
    return CopyControl(len(chunks), tested, in_chunk, contradicted, alone)


async def _measure_run(
    scored: ScoredRun,
    answers: Sequence[AnswerRecord],
    citations: dict[str, list[Citation]],
    ratings: dict[tuple[str, str], Rating],
    checker: SupportChecker,
    clock: Callable[[], float],
) -> RunMeasure:
    checks: dict[str, CitationCheck] = {}
    rule_ms: dict[str, float] = {}
    for answer in answers:
        started = clock()
        checks[answer.id] = check_citations(answer.answer, len(answer.evidence))
        rule_ms[answer.id] = (clock() - started) * 1000.0
    support = {
        a.id: await _timed_check(checker, a.answer, citations[a.id], clock)
        for a in answers
    }
    spread: dict[str, CheckOutcome] = {}
    for answer in answers:
        check = checks[answer.id]
        outcome = await _timed_check(
            checker, spread_grouped_markers(check), citations[answer.id], clock
        )
        coverage = marker_coverage(check)
        expected = coverage.marked + coverage.grouped
        if outcome.checked != expected:
            raise RunError(
                f"{scored.run.name}/{answer.id}: the spread-marker variant checked "
                f"{outcome.checked} sentences, expected {expected}"
            )
        spread[answer.id] = outcome

    verdicts = {a.id: a for a in scored.answers}
    measures = []
    for answer in answers:
        judged = verdicts[answer.id]
        measures.append(
            AnswerMeasure(
                id=answer.id,
                on_corpus=judged.type is not QuestionType.OFF_CORPUS,
                citation_status=checks[answer.id].status,
                coverage=marker_coverage(checks[answer.id]),
                support=support[answer.id],
                spread=spread[answer.id],
                rule_ms=rule_ms[answer.id],
                judge_faithful=judged.verdict.faithful,
                judge_citations_correct=judged.verdict.citations_correct,
                rating=ratings.get((scored.run.name, answer.id)),
            )
        )
    generator = scored.run.meta.get("generator", {})
    total = len(scored.run.questions)
    return RunMeasure(
        name=scored.run.name,
        generator=f"{generator.get('provider')}:{generator.get('model')}",
        subset_of=total if len(answers) < total else None,
        answers=tuple(measures),
    )


async def support_command(
    options: SupportOptions, services: SupportServices
) -> SupportReport:
    """Check every answer of the named runs; returns the numbers for the report.

    Everything is loaded and checked for consistency (run, verdicts, ratings, chunks)
    before the NLI model loads. One warm-up call loads the model, so no answer time
    includes it. A model failure raises `SupportCheckError`: there is no partial report.
    """
    if not options.runs or len(set(options.runs)) != len(options.runs):
        raise RunError("--run needs one or more distinct run names")
    ratings = _load_claude_ratings(options.ratings_paths)
    prepared: list[tuple[ScoredRun, list[AnswerRecord], dict[str, list[Citation]]]] = []
    # One client for all runs: the default client is shared and cannot be reopened.
    client = services.client_factory()
    try:
        for name in options.runs:
            scored = load_scored_run(
                name,
                judge_model=options.judge_model,
                golden_path=options.golden_path,
                gen_runs_dir=options.gen_runs_dir,
                judgements_dir=options.judgements_dir,
            )
            known = {a.id for a in scored.run.questions}
            stray = sorted(i for run, i in ratings if run == name and i not in known)
            if stray:
                raise RunError(
                    f"rated answers that run {name!r} does not have: {stray}"
                )
            answers = _selected(scored, options.questions)
            citations = await _citations(scored, answers, client)
            prepared.append((scored, answers, citations))
    finally:
        close = getattr(client, "close", None)
        if close is not None:
            await close()

    checker = services.checker_factory()
    warmup = Citation(
        title="warm-up", authors=[], year=0, doi=None, excerpt=_WARMUP_CHUNK
    )
    started = services.clock()
    await checker.check(_WARMUP_ANSWER, [warmup])
    load_seconds = services.clock() - started

    runs = [
        await _measure_run(scored, answers, citations, ratings, checker, services.clock)
        for scored, answers, citations in prepared
    ]
    chunks: dict[tuple[str, int], Citation] = {}
    for _, answers, citations in prepared:
        chunks.update(_cited_chunks(answers, citations))
    control = await copy_control(checker, chunks)
    return SupportReport(
        control=control,
        runs=tuple(runs),
        model_name=checker.model_name,
        judge_model=options.judge_model,
        load_seconds=load_seconds,
        git=git_version(services.git),
        ratings_files=tuple(p.name for p in options.ratings_paths),
        note=options.note,
    )


# ---------------------------------------------------------------------------
# Comparing verdicts
# ---------------------------------------------------------------------------

Verdict = Callable[[AnswerMeasure], bool]

METHODS: tuple[tuple[str, Verdict], ...] = (
    ("for scale: no to every answer with something to check", lambda a: not a.checked),
    ("citation rule alone", lambda a: a.rule_pass),
    ("support check alone", lambda a: a.support.all_supported),
    ("rule and support check", lambda a: a.rule_pass and a.support.all_supported),
    ("extra: support check, spread markers", lambda a: a.spread.all_supported),
    (
        "extra: rule and support check, spread markers",
        lambda a: a.rule_pass and a.spread.all_supported,
    ),
)
"""The yes/no verdicts compared with the raters. "Rule and support check" is what the
app would do if it adopted the check."""

Reference = Callable[[AnswerMeasure], bool | None]

REFERENCES: tuple[tuple[str, Reference], ...] = (
    ("judge, faithful", lambda a: a.judge_faithful),
    ("Claude, faithful", lambda a: a.rating.faithful if a.rating else None),
)
EXTRA_REFERENCES: tuple[tuple[str, Reference], ...] = (
    ("judge, citations correct", lambda a: a.judge_citations_correct),
    (
        "Claude, citations correct",
        lambda a: a.rating.citations_correct if a.rating else None,
    ),
)


@dataclass(frozen=True)
class Comparison:
    """One method against one reference over one group of answers."""

    kappa: KappaResult
    bad: int
    """Answers the reference says no to."""
    caught: int
    """... of which the method also says no."""
    good: int
    """Answers the reference says yes to."""
    rejected: int
    """... of which the method says no (false alarms)."""


def compare_verdicts(
    answers: Sequence[AnswerMeasure], method: Verdict, reference: Reference
) -> Comparison:
    """`method` against `reference` on the answers the reference has a verdict for."""
    pairs = [
        (method(a), expected) for a in answers if (expected := reference(a)) is not None
    ]
    return Comparison(
        kappa=cohen_kappa([m for m, _ in pairs], [r for _, r in pairs]),
        bad=sum(not r for _, r in pairs),
        caught=sum(not r and not m for m, r in pairs),
        good=sum(r for _, r in pairs),
        rejected=sum(r and not m for m, r in pairs),
    )


@dataclass(frozen=True)
class CloseCalls:
    """Close calls of one run, and how the judge agrees where they are."""

    sentences_with_premise: int
    close: int
    close_supported: int
    close_with_entailment: int
    with_close: tuple[AnswerMeasure, ...]
    without_close: tuple[AnswerMeasure, ...]
    """Answers with a checked sentence and no close call."""
    single: tuple[AnswerMeasure, ...]
    """Answers whose only checked sentence is a close call."""

    @property
    def share(self) -> float | None:
        if not self.sentences_with_premise:
            return None
        return self.close / self.sentences_with_premise


def close_calls(answers: Sequence[AnswerMeasure]) -> CloseCalls:
    sentences = [s for a in answers for s in a.support.sentences]
    return CloseCalls(
        sentences_with_premise=sum(s.has_premise for s in sentences),
        close=sum(s.close for s in sentences),
        close_supported=sum(s.close and s.supported for s in sentences),
        close_with_entailment=sum(s.close_with_entailment for s in sentences),
        with_close=tuple(a for a in answers if a.support.close_calls),
        without_close=tuple(
            a for a in answers if a.checked and not a.support.close_calls
        ),
        single=tuple(
            a for a in answers if a.support.checked == 1 and a.support.close_calls == 1
        ),
    )


def judge_agreement(answers: Sequence[AnswerMeasure]) -> tuple[int, int]:
    """(answers where the support verdict equals the judge's faithful, answers)."""
    same = sum(a.support.all_supported == a.judge_faithful for a in answers)
    return same, len(answers)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _of(part: int, whole: int) -> str:
    return f"{part} of {whole}"


def _times(values: Sequence[float], digits: int) -> list[str]:
    if not values:
        return ["0", "n/a", "n/a", "n/a"]
    median, p90 = np.percentile(values, [50, 90])
    return [
        str(len(values)),
        f"{median:.{digits}f}",
        f"{p90:.{digits}f}",
        f"{max(values):.{digits}f}",
    ]


def _yes(flag: bool | None) -> str:
    if flag is None:
        return "-"
    return "yes" if flag else "no"


def _groups(run: RunMeasure) -> list[tuple[str, list[AnswerMeasure]]]:
    return [
        ("all answers", list(run.answers)),
        ("with a checked sentence", [a for a in run.answers if a.checked]),
    ]


def _headline(run: RunMeasure) -> str:
    checked = [a for a in run.answers if a.checked]
    passed = sum(a.support.all_supported for a in checked)
    found = compare_verdicts(
        checked,
        lambda a: a.support.all_supported,
        lambda a: a.judge_faithful,
    )
    median = _times([a.support.elapsed_ms for a in checked], 0)[1]
    return (
        f"- `{run.name}`: the check had a sentence to read in "
        f"{_of(len(checked), len(run.answers))} answers and found every cited "
        f"sentence supported in {_of(passed, len(checked))}. Among those with "
        f"something to read, it said no to {_of(found.caught, found.bad)} answers "
        "the judge calls unfaithful (rightly) and to "
        f"{_of(found.rejected, found.good)} answers the judge calls faithful (false "
        f"alarms). Middle time for such an answer: {median} ms."
    )


def _summary_table(report: SupportReport) -> str:
    rows = []
    for run in report.runs:
        for label, method in METHODS:
            cells = [f"`{run.name}`", label]
            for _, answers in _groups(run):
                found = compare_verdicts(answers, method, lambda a: a.judge_faithful)
                cells.extend(
                    [
                        _kappa_cells(found.kappa)[0],
                        _of(found.caught, found.bad),
                        _of(found.rejected, found.good),
                    ]
                )
            rows.append(cells)
    return _table(
        [
            "Run",
            "Method",
            "Kappa, all",
            "Unfaithful caught, all",
            "Faithful rejected, all",
            "Kappa, checked",
            "Unfaithful caught, checked",
            "Faithful rejected, checked",
        ],
        rows,
    )


def _control_section(control: CopyControl) -> list[str]:
    low, high = CONTROL_WORDS
    return [
        "## Control: sentences copied from the chunks",
        "",
        "One sentence was copied word for word out of each cited chunk and checked "
        "like an answer sentence. Such a sentence is supported by definition, so a "
        "check that works should accept nearly all of them. Against its own chunk it "
        f"accepted {_of(control.supported_in_chunk, control.tested)}.",
        "",
        "Details:",
        "",
        _table(
            ["What the model read as the evidence", "Accepted", "Called contradiction"],
            [
                [
                    "the whole chunk, as the check does",
                    _of(control.supported_in_chunk, control.tested),
                    str(control.contradicted_in_chunk),
                ],
                [
                    "only the copied sentence itself",
                    _of(control.supported_alone, control.tested),
                    "not counted",
                ],
            ],
        ),
        "",
        f"- Chunks cited by a checked sentence: {control.chunks}. Tested: "
        f"{control.tested}. A chunk is tested if it holds a sentence of {low} to "
        f"{high} words without bracket numbers.",
        "- The copied sentence is the middle one of those that fit. No time is taken "
        "for the control.",
        "",
    ]


def _definitions(report: SupportReport) -> list[str]:
    note = [f"- Notes on this measurement: {report.note}"] if report.note else []
    return [
        "## What was measured",
        "",
        "The support check asks a small local model whether a cited chunk (a piece of "
        "a paper) really implies the sentence that cites it. The citation rule only "
        "looks at the source numbers and reads no paper text.",
        "",
        "Details:",
        f"- Support check: natural language inference (NLI) model "
        f"`{report.model_name}`. A sentence is supported when the top class is "
        '"entailment" (the chunk implies the sentence). With several source numbers, '
        "the cited chunk with the highest entailment probability decides. A source "
        "number outside the evidence gives no chunk to read: not supported.",
        "- The chunk it reads is the paper text only. The answer model and the judge "
        "also saw a label line with title, section and page.",
        "- An answer passes the support check when no checked sentence is unsupported. "
        "With nothing to check it passes too: that is how the check's own result "
        "behaves, so every table also shows the answers with a checked sentence alone.",
        "- Citation rule passes: status `ok` or `not_covered`.",
        '- "For scale": reads nothing and says no to every answer that has something '
        "to check. A check that does no better than this adds nothing.",
        '- "Rule and support check": passes only if both pass. This is what the app '
        "would do if it adopted the check.",
        '- "Extra, spread markers": not the check as built. Where only the last '
        "sentence of a paragraph carries source numbers, they are copied onto the "
        "sentences before it, as the judge's instructions count them.",
        "- Judge's faithful: every factual claim in the answer is supported by any "
        "evidence item, cited or not. The check reads only cited sentences against "
        "their cited chunks, so the two ask related but different questions. "
        '"Citations correct" (every source number supports its sentence) is closer, '
        "and is shown as an extra comparison.",
        f"- Judge: `{report.judge_model}`, stored verdicts, nothing judged again. "
        f"Claude's ratings: {', '.join(f'`{n}`' for n in report.ratings_files)}.",
        "- Kappa: agreement after removing agreement by chance (1 = perfect, 0 = "
        "chance). Range: bootstrap 95 % percentile range, 1000 resamples, seed 0. "
        "Undefined when one side gives the same answer for every item; it is then not "
        "reported as 0.",
        '- "Unfaithful caught": of the answers the rater says no to, how many the '
        'method also says no to. "Faithful rejected": of the answers the rater says '
        "yes to, how many the method says no to (false alarms).",
        f"- Times: one pass per answer after one warm-up call. Loading the model and "
        f"the warm-up took {report.load_seconds:.1f} s and is in no answer time. "
        "Reading the chunks from the search index is not timed (the app has them "
        "already).",
        f"- Code version: git `{report.git}`.",
        *note,
        "",
    ]


def _coverage_section(run: RunMeasure) -> list[str]:
    fields = (
        ("Carry a source number: checked", "marked"),
        (
            "No number, only the paragraph's last sentence has one: skipped (the "
            "judge's instructions count it)",
            "grouped",
        ),
        (
            "No number, an earlier sentence of the paragraph has one: skipped",
            "other_unmarked",
        ),
        ("No number anywhere in the paragraph: skipped", "no_marker_paragraph"),
    )
    rows = []
    for label, name in fields:
        counts = [int(getattr(a.coverage, name)) for a in run.answers]
        rows.append([label, str(sum(counts)), str(sum(c > 0 for c in counts))])
    total = sum(a.coverage.sentences for a in run.answers)
    rows.append(
        [
            "All sentences except the fixed not-covered one",
            str(total),
            str(sum(a.coverage.sentences > 0 for a in run.answers)),
        ]
    )
    fixed = [a.coverage.not_covered for a in run.answers]
    rows.append(
        [
            'The fixed "not covered" sentence: skipped by design',
            str(sum(fixed)),
            str(sum(c > 0 for c in fixed)),
        ]
    )
    sentences = [s for a in run.answers for s in a.support.sentences]
    no_premise = sum(not s.has_premise for s in sentences)
    grouped = sum(a.coverage.grouped for a in run.answers)
    affected = [a for a in run.answers if a.coverage.grouped]
    flipped = sum(a.support.all_supported != a.spread.all_supported for a in affected)
    pairs = [a.support.pairs for a in run.answers if a.checked]
    return [
        "### Which sentences the check reads",
        "",
        f"The check read {len(sentences)} of {total} sentences. Skipped although "
        "the judge's instructions count them as cited, because their source numbers "
        f"stand only at the end of the paragraph: {grouped}.",
        "",
        "Details:",
        "",
        _table(["Sentences", "Count", "Answers with at least one"], rows),
        "",
        f"- Checked sentences with no chunk to read (number outside the evidence): "
        f"{no_premise}.",
        f"- Copying the end numbers onto the {grouped} skipped sentences changes the "
        f"check's pass or fail on {_of(flipped, len(affected))} affected answers.",
        f"- Chunk and sentence pairs scored: {sum(pairs)} in all, median "
        f"{np.median(pairs) if pairs else 0:g} per answer with a checked sentence, "
        f"most {max(pairs, default=0)}.",
        "",
    ]


def _verdict_section(run: RunMeasure) -> list[str]:
    checked = [a for a in run.answers if a.checked]
    empty = [a for a in run.answers if not a.checked]
    passed = sum(a.support.all_supported for a in checked)
    sentences = sum(a.support.checked for a in checked)
    supported = sum(a.support.supported for a in checked)
    statuses: dict[str, list[AnswerMeasure]] = {}
    for answer in empty:
        statuses.setdefault(answer.citation_status, []).append(answer)
    empty_rows = [
        [
            f"`{status}`",
            str(len(group)),
            str(sum(a.on_corpus for a in group)),
            str(sum(a.judge_faithful for a in group)),
            str(sum(not a.judge_faithful for a in group)),
        ]
        for status, group in sorted(statuses.items())
    ]
    classes = [s.label for a in checked for s in a.support.sentences]
    method_rows = [
        [
            label,
            _of(sum(method(a) for a in run.answers), len(run.answers)),
            _of(sum(method(a) for a in checked), len(checked)),
        ]
        for label, method in METHODS
    ]
    rater_rows = []
    for label, reference in (*REFERENCES, *EXTRA_REFERENCES):
        cells = [label]
        for _, answers in _groups(run):
            values = [v for a in answers if (v := reference(a)) is not None]
            cells.append(_of(sum(values), len(values)))
        rater_rows.append(cells)
    fixed_only_unfaithful = [
        a.id
        for a in empty
        if a.citation_status == "not_covered"
        and not a.coverage.sentences
        and not a.judge_faithful
    ]
    out = [
        "### Answers",
        "",
        f"All cited sentences were supported in {_of(passed, len(checked))} answers "
        f"that had one. {len(empty)} answers had nothing to check.",
        "",
        "Details:",
        f"- Answers with a checked sentence: {len(checked)}. All cited sentences "
        f"supported: {passed}.",
        f"- Over all {len(run.answers)} answers, counting nothing to check as a pass: "
        f"{passed + len(empty)}.",
        f"- Sentences: {_of(supported, sentences)} checked sentences supported. "
        'The others: "neutral" (the chunk neither implies nor denies it) '
        f'{classes.count("neutral")}, "contradiction" '
        f"{classes.count('contradiction')}, no chunk to read "
        f"{classes.count(None)}.",
        "",
        _table(["Method", "Passes, all answers", "Passes, checked"], method_rows),
        "",
        _table(["Rater says yes", "All answers", "Checked"], rater_rows),
        "",
        "Answers with nothing to check, by citation-rule status (the check passes all "
        "of them):",
        "",
        _table(
            [
                "Status",
                "Answers",
                "Answerable questions",
                "Judge: faithful",
                "Judge: not faithful",
            ],
            empty_rows,
        )
        if empty_rows
        else "None.",
        "",
    ]
    if fixed_only_unfaithful:
        out.extend(
            [
                "- The judge calls these answers unfaithful although they hold only "
                'the fixed "not covered" sentence, which its own instructions count '
                f"as faithful: {', '.join(fixed_only_unfaithful)}. The check and the "
                "rule pass them, so they lower both in the all-answers comparison.",
                "",
            ]
        )
    return out


def _time_section(run: RunMeasure) -> list[str]:
    checked = [a for a in run.answers if a.checked]
    rows = [
        [
            "support check, answers with a checked sentence",
            *_times([a.support.elapsed_ms for a in checked], 1),
        ],
        [
            "support check, all answers",
            *_times([a.support.elapsed_ms for a in run.answers], 1),
        ],
        [
            "extra: spread markers, answers with a checked sentence",
            *_times([a.spread.elapsed_ms for a in checked], 1),
        ],
        [
            "citation rule alone, all answers",
            *_times([a.rule_ms for a in run.answers], 3),
        ],
    ]
    median = _times([a.support.elapsed_ms for a in checked], 0)
    return [
        "### Time per answer",
        "",
        f"When the check had something to read it took {median[1]} ms for the middle "
        f"answer and {median[2]} ms for the slow case (90th percentile: nine in ten "
        "were faster).",
        "",
        "Details:",
        "",
        _table(
            ["What", "Answers", "Median ms", "90th percentile ms", "Longest ms"], rows
        ),
        "",
        "- An answer with nothing to check returns without running the model, so the "
        '"all answers" median is low when many answers have nothing to check.',
        "",
    ]


def _agreement_table(
    run: RunMeasure, references: Sequence[tuple[str, Reference]]
) -> str:
    rows = []
    for ref_label, reference in references:
        for group_label, answers in _groups(run):
            for method_label, method in METHODS:
                found = compare_verdicts(answers, method, reference)
                rows.append(
                    [
                        ref_label,
                        group_label,
                        method_label,
                        str(found.kappa.n),
                        *_kappa_cells(found.kappa),
                        _of(found.caught, found.bad),
                        _of(found.rejected, found.good),
                    ]
                )
    return _table(
        [
            "Rater",
            "Answers",
            "Method",
            "n",
            "Kappa",
            "95 % range",
            "Same verdict",
            "Rater's no caught",
            "Rater's yes rejected",
        ],
        rows,
    )


def _agreement_section(run: RunMeasure) -> list[str]:
    rated = [a for a in run.answers if a.rating]
    rated_checked = sum(a.checked for a in rated)
    between = compare_verdicts(
        rated,
        lambda a: a.judge_faithful,
        lambda a: a.rating.faithful if a.rating else None,
    )
    kappa, interval, same = _kappa_cells(between.kappa)
    return [
        "### Agreement with the judge and Claude",
        "",
        f"Claude rated {len(rated)} of these answers, {rated_checked} of them with a "
        "checked sentence, so every number against Claude rests on very few answers.",
        "",
        "Details, against the planned reference (faithful):",
        "",
        _agreement_table(run, REFERENCES),
        "",
        f"- For scale, the judge against Claude on faithful over the {len(rated)} "
        f"rated answers: kappa {kappa}, range {interval}, same verdict {same}.",
        "",
        "Details, extra comparison against citations correct:",
        "",
        _agreement_table(run, EXTRA_REFERENCES),
        "",
    ]


def _close_section(run: RunMeasure) -> list[str]:
    calls = close_calls(run.answers)
    share = "n/a" if calls.share is None else f"{calls.share * 100:.0f} %"
    same_close = judge_agreement(calls.with_close)
    same_other = judge_agreement(calls.without_close)
    same_single = judge_agreement(calls.single)
    rows = [
        [
            a.id,
            str(a.support.checked),
            str(a.support.close_calls),
            _yes(a.support.all_supported),
            _yes(a.judge_faithful),
        ]
        for a in calls.with_close
    ]
    return [
        "### Close calls",
        "",
        f"{_of(calls.close, calls.sentences_with_premise)} checked sentences were "
        f"close calls ({share}). On the answers that hold one, the check and the judge "
        f"gave the same verdict on {_of(*same_close)}.",
        "",
        "Details:",
        f"- Close call: the two highest class probabilities are less than "
        f"{CLOSE_CALL_GAP} apart.",
        f"- Of the {calls.close} close calls, {calls.close_supported} were labelled "
        f"supported. In {calls.close_with_entailment}, entailment is one of the two "
        "close classes, so a small change could flip pass and fail.",
        "- The judge gives one verdict per answer, not per sentence. Agreement below "
        "compares the check's answer verdict with the judge's faithful.",
        f"- Answers with at least one close call: {len(calls.with_close)}. Same "
        f"verdict: {_of(*same_close)}.",
        f"- Answers with a checked sentence and no close call: "
        f"{len(calls.without_close)}. Same verdict: {_of(*same_other)}.",
        f"- Answers whose only checked sentence is a close call: {len(calls.single)}. "
        f"Same verdict: {_of(*same_single)}.",
        "",
        _table(
            [
                "Question",
                "Checked sentences",
                "Close calls",
                "Check passes",
                "Judge: faithful",
            ],
            rows,
        )
        if rows
        else "No close calls.",
        "",
    ]


def _short_section(run: RunMeasure) -> list[str]:
    checked = [a for a in run.answers if a.checked]
    short = [a for a in checked if a.support.has_short]
    others = [a for a in checked if not a.support.has_short]
    sentences = [s for a in checked for s in a.support.sentences if s.short]
    supported = sum(s.supported for s in sentences)
    total = sum(a.support.checked for a in checked)
    rows = []
    for label, answers in (
        ("holds a very short sentence", short),
        ("only longer sentences", others),
    ):
        found = compare_verdicts(
            answers, lambda a: a.support.all_supported, lambda a: a.judge_faithful
        )
        rows.append(
            [
                label,
                str(len(answers)),
                _of(*judge_agreement(answers)),
                _kappa_cells(found.kappa)[0],
                _of(found.caught, found.bad),
                _of(found.rejected, found.good),
            ]
        )
    ids = ", ".join(a.id for a in short) or "none"
    return [
        "### Very short answers",
        "",
        f"{_of(len(sentences), total)} checked sentences have fewer than "
        f"{SHORT_SENTENCE_WORDS} words, and the check found {supported} of them "
        "supported. It never sees the question, so a bare number or a one-word reply "
        "gives it little to judge.",
        "",
        "Details:",
        f"- Answers that hold such a sentence: {ids}.",
        "",
        _table(
            [
                "Checked answers",
                "Answers",
                "Same verdict as the judge",
                "Kappa",
                "Unfaithful caught",
                "Faithful rejected",
            ],
            rows,
        ),
        "",
    ]


def _answer_rows(run: RunMeasure) -> list[str]:
    rows = [
        [
            a.id,
            str(a.support.checked),
            str(a.support.supported),
            str(a.support.close_calls),
            str(a.coverage.sentences - a.coverage.marked),
            f"`{a.citation_status}`",
            _yes(a.judge_faithful),
            _yes(a.judge_citations_correct),
            _yes(a.rating.faithful if a.rating else None),
            f"{a.support.elapsed_ms:.0f}",
        ]
        for a in run.answers
        if a.checked
    ]
    return [
        "### Every answer with a checked sentence",
        "",
        "One row per answer, so any number above can be traced to its questions.",
        "",
        "Details:",
        "",
        _table(
            [
                "Question",
                "Checked",
                "Supported",
                "Close",
                "Skipped (no number)",
                "Rule status",
                "Judge faithful",
                "Judge citations",
                "Claude faithful",
                "ms",
            ],
            rows,
        )
        if rows
        else "None.",
        "",
    ]


def render_support(report: SupportReport) -> str:
    """The markdown report: ids and numbers only."""
    subset = [
        f"Subset: `{r.name}` measured {len(r.answers)} of {r.subset_of} answers. "
        "This is not a result for the whole run."
        for r in report.runs
        if r.subset_of is not None
    ]
    out = [
        "# Support check measured",
        "",
        f"Note: {SUPPORT_CAVEAT}.",
        "",
        *([*subset, ""] if subset else []),
        "## Result",
        "",
        "The numbers below are for the owner's choice whether the app adopts the "
        "support check. This report does not decide it.",
        "",
        "Details:",
        *(_headline(run) for run in report.runs),
        *(
            [
                "- Control: sentences copied word for word from a cited chunk were "
                "accepted against that chunk "
                f"{_of(report.control.supported_in_chunk, report.control.tested)} "
                "times."
            ]
            if report.control
            else []
        ),
        "",
        "Each method against the judge's faithful, over all answers and over the "
        "answers with a checked sentence:",
        "",
        _summary_table(report),
        "",
        *_definitions(report),
        *(_control_section(report.control) if report.control else []),
    ]
    for run in report.runs:
        out.extend(
            [
                f"## Run `{run.name}`",
                "",
                f"Answer model `{run.generator}`, {len(run.answers)} answers.",
                "",
                *_coverage_section(run),
                *_short_section(run),
                *_verdict_section(run),
                *_time_section(run),
                *_agreement_section(run),
                *_close_section(run),
                *_answer_rows(run),
            ]
        )
    return "\n".join(out)


__all__ = [
    "DEFAULT_RATINGS_PATHS",
    "METHODS",
    "SHORT_SENTENCE_WORDS",
    "AnswerMeasure",
    "CheckOutcome",
    "CloseCalls",
    "Comparison",
    "CopyControl",
    "MarkerCoverage",
    "RunMeasure",
    "SentenceOutcome",
    "SupportOptions",
    "SupportReport",
    "SupportServices",
    "close_calls",
    "compare_verdicts",
    "copied_sentence",
    "copy_control",
    "entailment_is_close",
    "judge_agreement",
    "marker_coverage",
    "render_support",
    "spread_grouped_markers",
    "support_command",
]
