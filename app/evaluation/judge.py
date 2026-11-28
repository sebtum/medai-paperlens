"""The answer judge, the "answer passes" score and the run comparison (Phase 11, T6).

A *judge pass* reads a generation run (`data/eval/gen_runs/<run>.json`) and asks a
Gemini model, one answer at a time, five yes/no questions with a short reason
(`JudgeVerdict`). The verdicts go to `data/eval/judgements/<run>__<judge>.jsonl`.

- The judge sees the question, the numbered evidence exactly as the generator saw it,
  and the answer. The evidence is rebuilt with the same prompt builder the runner used,
  from Qdrant by `(paper_id, chunk_index)`, and is never written to disk.
- `JUDGE_RUBRIC` is one constant. Claude's blind ratings (the calibration sample) use
  the same words, so the judge and Claude answer the same questions.
- The judgement file starts with a `meta` line. Each later line is one answer: the
  verdict (or an error), the answer hash and the config hash. The config hash covers
  the prompt text, the model, the temperature and the schema version. A stopped pass
  resumes: an answer with a verdict that matches both hashes is skipped.
- Calls are spaced to stay under the free-tier limit (15 a minute). A rate-limit error
  stops the pass cleanly and keeps every finished verdict. A malformed verdict is
  retried once, then recorded as `judge_error`.
- Comparison refuses a run with a missing, failed or stale verdict.

The judge is an LLM. It is checked only against Claude's ratings (also an LLM); no
human rater is involved. The golden set is LLM-labelled (Claude), not human-verified.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import logging
import os
import random
import re
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from pydantic import BaseModel, Field, field_validator
from qdrant_client import AsyncQdrantClient

from app.evaluation.agreement import (
    KappaResult,
    RepeatResult,
    cohen_kappa,
    repeat_agreement,
)
from app.evaluation.compare import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    PairedScores,
    Verdict,
    paired_score_comparison,
    verdict,
)
from app.evaluation.generation import (
    DEFAULT_GEN_RUNS_DIR,
    AnswerRecord,
    GenRun,
    _citation,
    load_gen_run,
)
from app.evaluation.golden import GoldenEntry, QuestionType, golden_sha256, load_golden
from app.evaluation.runner import (
    DEFAULT_GOLDEN,
    DEFAULT_RUNS_DIR,
    EVAL_DIR,
    RunError,
    load_runs,
)
from app.evaluation.target import fetch_chunk_payloads
from app.llm.gemini import GeminiClient, StructuredOutputError
from app.workflow.generate import build_generation_prompt

logger = logging.getLogger(__name__)

DEFAULT_JUDGEMENTS_DIR = EVAL_DIR / "judgements"
DEFAULT_JUDGE_MODEL = "gemini-3.5-flash-lite"
JUDGE_TEMPERATURE = 0.0
JUDGE_SCHEMA_VERSION = "1"
JUDGE_CALLS_PER_MINUTE = 15
"""Free-tier limit of the flash-lite models (AI Studio dashboard, 2026-11-21)."""
SPACING_SECONDS = 60.0 / JUDGE_CALLS_PER_MINUTE
MALFORMED_RETRIES = 1
STABILITY_SAMPLE = 20
STABILITY_SEED = 0
ERROR_PREFIX = "judge_error"

CRITERIA: tuple[str, ...] = (
    "faithful",
    "citations_correct",
    "relevant",
    "says_not_covered",
)
"""The four yes/no questions, in rubric order. Also the columns of a ratings file."""

JUDGE_NOTE = (
    "The judge is an LLM (Gemini). It is checked only against Claude's ratings, "
    "which are also an LLM's: no human rater is involved. The golden set the "
    "questions come from is LLM-labelled (Claude), not human-verified."
)

JUDGE_RUBRIC = """\
You check one answer, written by a language model, against the evidence it was given. \
Use only the evidence below, never your own knowledge. Answer each question with \
true or false.

1. faithful: every factual claim in the answer is supported by the evidence. A claim \
the evidence does not support makes this false.
2. citations_correct: every [n] marker points at an evidence item that supports the \
sentence it follows. Markers grouped at the end of a paragraph count for every \
sentence in that paragraph. A marker number that does not exist, or a marker on an \
item that does not support the sentence, makes this false. A factual sentence without \
any marker makes this false.
3. relevant: the answer gives information that addresses the question that was asked. \
An answer that only says the papers do not cover the question is not relevant.
4. says_not_covered: the answer says the provided papers do not cover the question \
(for example "The provided papers do not cover this question."). Judge this on its \
own, whatever the other answers are.

Also fill unsupported_claims with at most 3 short claims (in your own words) that the \
evidence does not support. Leave it empty if there are none. Give a reason of at most \
2 sentences.

Rule: an answer that only says the papers do not cover the question, and makes no \
other claim, counts as faithful and as citations_correct (both true).\
"""

JUDGE_PROMPT_TEMPLATE = (
    JUDGE_RUBRIC + "\n\nQuestion:\n{question}\n\nEvidence (numbered as the answer's "
    "author saw it):\n{evidence}\n\nAnswer to check:\n{answer}\n"
)

_CLAIM_MAX_CHARS = 300
_REASON_MAX_CHARS = 500
_MAX_CLAIMS = 3
_NO_BUDGET = 10**9
"""Evidence refs in a run file already survived the generator's budget guard."""


class JudgeVerdict(BaseModel):
    """The judge's structured answer for one answer (schema version 1).

    The length limits are in the schema so the model sees them. A reply that goes a
    little over is cut to size before it is checked, so a cosmetic overrun does not
    cost a call.
    """

    faithful: bool
    citations_correct: bool
    relevant: bool
    says_not_covered: bool
    unsupported_claims: list[Annotated[str, Field(max_length=_CLAIM_MAX_CHARS)]] = (
        Field(max_length=_MAX_CLAIMS)
    )
    reason: str = Field(max_length=_REASON_MAX_CHARS)

    @field_validator("unsupported_claims", mode="before")
    @classmethod
    def _cut_claims(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [
                item[:_CLAIM_MAX_CHARS] if isinstance(item, str) else item
                for item in value[:_MAX_CLAIMS]
            ]
        return value

    @field_validator("reason", mode="before")
    @classmethod
    def _cut_reason(cls, value: Any) -> Any:
        return value[:_REASON_MAX_CHARS] if isinstance(value, str) else value


def render_judge_prompt(question: str, evidence: str, answer: str) -> str:
    """The full judge prompt. Claude's blind ratings use the rubric inside it."""
    return JUDGE_PROMPT_TEMPLATE.format(
        question=question, evidence=evidence, answer=answer
    )


def judge_config_sha256(model: str, temperature: float = JUDGE_TEMPERATURE) -> str:
    """Hash of everything that decides a verdict besides the question and the answer."""
    payload = json.dumps(
        {
            "prompt": JUDGE_PROMPT_TEMPLATE,
            "model": model,
            "temperature": temperature,
            "schema_version": JUDGE_SCHEMA_VERSION,
            "schema": JudgeVerdict.model_json_schema(),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def answer_sha256(answer: str) -> str:
    return hashlib.sha256(answer.encode("utf-8")).hexdigest()


def judge_file_stem(run_name: str, judge_model: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", judge_model)
    return f"{run_name}__{safe}"


def judgements_path(directory: Path, run_name: str, judge_model: str) -> Path:
    return directory / f"{judge_file_stem(run_name, judge_model)}.jsonl"


# ---------------------------------------------------------------------------
# Errors and services
# ---------------------------------------------------------------------------


class JudgementsFormatError(ValueError):
    """A judgement or ratings file is unreadable."""


class JudgePassStoppedError(RunError):
    """The pass stopped early (rate limit or call error); finished verdicts are kept."""


class JudgementsIncompleteError(RunError):
    """A run has a missing, failed or stale verdict, so it cannot be scored."""


def is_rate_limit_error(exc: BaseException) -> bool:
    """A 429 from the Gemini SDK (its errors carry `code`) or a quota message."""
    if getattr(exc, "code", None) == 429 or getattr(exc, "status_code", None) == 429:
        return True
    text = f"{type(exc).__name__} {exc}".lower()
    return "resource_exhausted" in text or "rate limit" in text


def _default_client() -> AsyncQdrantClient:
    from app.retrieval.client import get_async_client

    return get_async_client()


def _default_judge(model: str) -> Any:
    return GeminiClient(model)


@dataclass
class JudgeServices:
    """Everything that touches the outside world, replaceable in tests.

    `sleep` and `clock` drive the spacing between calls; tests pass a fake pair (or
    `spacing_s=0`) so nothing waits.
    """

    client_factory: Callable[[], AsyncQdrantClient] = _default_client
    judge_factory: Callable[[str], Any] = _default_judge
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    clock: Callable[[], float] = time.monotonic
    spacing_s: float = SPACING_SECONDS


class _Pacer:
    """Waits so that two calls start at least `spacing_s` apart."""

    def __init__(self, services: JudgeServices) -> None:
        self._services = services
        self._last: float | None = None

    async def wait(self) -> None:
        now = self._services.clock()
        if self._last is not None:
            remaining = self._last + self._services.spacing_s - now
            if remaining > 0:
                await self._services.sleep(remaining)
                now = self._services.clock()
        self._last = now


# ---------------------------------------------------------------------------
# Judgement files
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JudgementRecord:
    """One answer's verdict, or the error that replaced it."""

    id: str
    answer_sha256: str
    config_sha256: str
    verdict: JudgeVerdict | None = None
    error: str | None = None

    def usable_for(self, answer_hash: str, config_hash: str) -> bool:
        """A verdict (not an error) judged on this answer with this judge config."""
        return (
            self.verdict is not None
            and self.answer_sha256 == answer_hash
            and self.config_sha256 == config_hash
        )


@dataclass(frozen=True)
class Judgements:
    """A judgement file: meta (a plain dict) and one record per answer id."""

    meta: dict[str, Any]
    records: dict[str, JudgementRecord] = field(default_factory=dict)


def _record_to_json(record: JudgementRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "answer_sha256": record.answer_sha256,
        "config_sha256": record.config_sha256,
        "verdict": record.verdict.model_dump() if record.verdict else None,
        "error": record.error,
    }


def judgements_to_text(judgements: Judgements) -> str:
    lines = [json.dumps({"meta": judgements.meta}, ensure_ascii=False)]
    lines.extend(
        json.dumps(_record_to_json(judgements.records[i]), ensure_ascii=False)
        for i in sorted(judgements.records)
    )
    return "\n".join(lines) + "\n"


def save_judgements(judgements: Judgements, path: Path | str) -> None:
    """Write the whole file through a temporary file; it appears complete or not."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        temporary.write_text(
            judgements_to_text(judgements), encoding="utf-8", newline="\n"
        )
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def load_judgements(path: Path | str) -> Judgements:
    """Read a judgement file; errors name the file and the line."""
    source = Path(path)
    lines = [ln for ln in source.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise JudgementsFormatError(f"{source}: empty file")
    try:
        head = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise JudgementsFormatError(f"{source}: line 1: invalid JSON") from exc
    if not isinstance(head, dict) or not isinstance(head.get("meta"), dict):
        raise JudgementsFormatError(f"{source}: line 1 must be an object with 'meta'")
    records: dict[str, JudgementRecord] = {}
    for number, line in enumerate(lines[1:], start=2):
        try:
            raw = json.loads(line)
            raw_verdict = raw["verdict"]
            record = JudgementRecord(
                id=str(raw["id"]),
                answer_sha256=str(raw["answer_sha256"]),
                config_sha256=str(raw["config_sha256"]),
                verdict=(
                    JudgeVerdict.model_validate(raw_verdict)
                    if raw_verdict is not None
                    else None
                ),
                error=raw.get("error"),
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise JudgementsFormatError(
                f"{source}: line {number}: {type(exc).__name__}"
            ) from exc
        records[record.id] = record
    return Judgements(meta=dict(head["meta"]), records=records)


def _judgement_meta(
    run_name: str, judge_model: str, config_hash: str
) -> dict[str, Any]:
    return {
        "run": run_name,
        "judge_model": judge_model,
        "temperature": JUDGE_TEMPERATURE,
        "schema_version": JUDGE_SCHEMA_VERSION,
        "prompt_sha256": hashlib.sha256(
            JUDGE_PROMPT_TEMPLATE.encode("utf-8")
        ).hexdigest(),
        "config_sha256": config_hash,
        "calls_per_minute": JUDGE_CALLS_PER_MINUTE,
        "note": JUDGE_NOTE,
        "updated_utc": datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
    }


# ---------------------------------------------------------------------------
# Evidence and one judge call
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JudgeItem:
    """What the judge reads for one answer. Held in memory only."""

    id: str
    question: str
    evidence: str
    answer: str


def _section_fallbacks(
    run: GenRun, runs_dir: Path, golden_sha: str, golden_path: Path
) -> dict[tuple[str, int], str]:
    """Hit sections of the stored retrieval run (the runner's fallback, rarely used)."""
    name = str(run.meta.get("retrieval", {}).get("run", ""))
    try:
        (retrieval,) = load_runs([name], runs_dir, golden_sha, golden_path)
    except Exception as exc:  # missing file or other golden: use payload sections only
        logger.warning("retrieval run %r not usable for sections: %s", name, exc)
        return {}
    return {
        (h.paper_id, h.chunk_index): h.section
        for question in retrieval.questions
        for h in question.hits
    }


async def build_judge_items(
    run: GenRun,
    entries: Mapping[str, GoldenEntry],
    answers: Sequence[AnswerRecord],
    services: JudgeServices,
    *,
    runs_dir: Path,
    golden_path: Path,
) -> list[JudgeItem]:
    """Rebuild each answer's evidence block exactly as the generator saw it.

    Reads the chunk payloads from the run's Qdrant collection and formats them with
    `build_generation_prompt` (the builder the runner and the app use), so numbering,
    labels and wording are identical. Nothing is written to disk.
    """
    if not answers:
        return []
    collection = run.meta.get("retrieval", {}).get("collection")
    if not isinstance(collection, str) or not collection:
        raise RunError(f"run {run.name!r} names no retrieval collection")
    refs = {ref for answer in answers for ref in answer.evidence}
    client = services.client_factory()
    try:
        payloads = await fetch_chunk_payloads(client, collection, refs)
    finally:
        close = getattr(client, "close", None)
        if close is not None:
            await close()
    absent = sorted(f"{p}:{i}" for p, i in refs if (p, i) not in payloads)
    if absent:
        raise RunError(
            f"chunks missing in collection {collection!r} (stale index?): "
            + ", ".join(absent)
        )
    sections = _section_fallbacks(
        run, runs_dir, str(run.meta["retrieval"]["golden_sha256"]), golden_path
    )
    items: list[JudgeItem] = []
    for answer in answers:
        citations = [
            _citation(ref, payloads[ref], sections.get(ref, ""))
            for ref in answer.evidence
        ]
        # Template "{evidence}" returns the evidence block alone; refs already passed
        # the runner's budget guard, so no budget applies here.
        block = build_generation_prompt(
            entries[answer.id].question,
            citations,
            template="{evidence}",
            budget_tokens=_NO_BUDGET,
        )
        items.append(
            JudgeItem(
                id=answer.id,
                question=entries[answer.id].question,
                evidence=block.text,
                answer=answer.answer,
            )
        )
    return items


async def judge_item(
    judge: Any, item: JudgeItem, pacer: _Pacer
) -> tuple[JudgeVerdict | None, str | None]:
    """One answer through the judge: `(verdict, None)` or `(None, error text)`.

    A malformed verdict is retried once. Any other error (rate limit, network)
    propagates, so the pass can stop.
    """
    prompt = render_judge_prompt(item.question, item.evidence, item.answer)
    last_error = ""
    for _ in range(1 + MALFORMED_RETRIES):
        await pacer.wait()
        try:
            result = await judge.generate_structured(
                prompt, JudgeVerdict, temperature=JUDGE_TEMPERATURE
            )
        except StructuredOutputError as exc:
            last_error = str(exc)
            logger.warning("%s: malformed verdict: %s", item.id, exc)
            continue
        return result, None
    return None, f"{ERROR_PREFIX}: {last_error}"


# ---------------------------------------------------------------------------
# The judge pass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JudgeOptions:
    run: str
    judge_model: str = DEFAULT_JUDGE_MODEL
    questions: tuple[str, ...] = ()
    golden_path: Path = DEFAULT_GOLDEN
    runs_dir: Path = DEFAULT_RUNS_DIR
    gen_runs_dir: Path = DEFAULT_GEN_RUNS_DIR
    judgements_dir: Path = DEFAULT_JUDGEMENTS_DIR


def gen_run_path(directory: Path, name: str) -> Path:
    return directory / f"{name}.json"


def _load_run_and_golden(
    options_run: str, gen_runs_dir: Path, golden_path: Path
) -> tuple[GenRun, dict[str, GoldenEntry]]:
    """The run and the golden entries; refuses a run made on another golden file."""
    path = gen_run_path(gen_runs_dir, options_run)
    if not path.is_file():
        raise RunError(f"generation run not found: {path}")
    run = load_gen_run(path)
    current = golden_sha256(golden_path)
    recorded = run.meta.get("retrieval", {}).get("golden_sha256")
    if recorded != current:
        raise RunError(
            f"run {run.name!r} was made on golden sha256 {str(recorded)[:12]}, "
            f"but {golden_path} is {current[:12]}"
        )
    entries = {e.id: e for e in load_golden(golden_path)}
    unknown = [q.id for q in run.questions if q.id not in entries]
    if unknown:
        raise RunError(f"run {run.name!r} has questions not in golden: {unknown}")
    return run, entries


def _select_answers(run: GenRun, wanted: Iterable[str]) -> list[AnswerRecord]:
    ids = list(wanted)
    if not ids:
        return list(run.questions)
    have = {q.id for q in run.questions}
    unknown = [i for i in ids if i not in have]
    if unknown:
        raise RunError(f"run {run.name!r} has no answer for: {', '.join(unknown)}")
    chosen = set(ids)
    return [q for q in run.questions if q.id in chosen]


async def judge_command(options: JudgeOptions, services: JudgeServices) -> list[str]:
    """Judge the answers of one run; returns the lines to print.

    Raises `JudgePassStoppedError` (after saving) when a call fails for a reason other
    than a malformed verdict; the file holds every verdict finished so far.
    """
    run, entries = _load_run_and_golden(
        options.run, options.gen_runs_dir, options.golden_path
    )
    answers = _select_answers(run, options.questions)
    config_hash = judge_config_sha256(options.judge_model)
    path = judgements_path(options.judgements_dir, run.name, options.judge_model)
    existing = load_judgements(path) if path.is_file() else None
    records: dict[str, JudgementRecord] = dict(existing.records) if existing else {}

    todo = [
        a
        for a in answers
        if not (
            a.id in records
            and records[a.id].usable_for(answer_sha256(a.answer), config_hash)
        )
    ]
    skipped = len(answers) - len(todo)
    meta = _judgement_meta(run.name, options.judge_model, config_hash)
    done = 0
    errors = 0
    stop_message: str | None = None

    if todo:
        items = await build_judge_items(
            run,
            entries,
            todo,
            services,
            runs_dir=options.runs_dir,
            golden_path=options.golden_path,
        )
        pacer = _Pacer(services)
        async with services.judge_factory(options.judge_model) as judge:
            for item in items:
                try:
                    verdict_, error = await judge_item(judge, item, pacer)
                except Exception as exc:
                    kind = (
                        "rate limit reached"
                        if is_rate_limit_error(exc)
                        else f"call failed ({type(exc).__name__})"
                    )
                    stop_message = (
                        f"stopped at {item.id}: {kind}. {done} verdict(s) saved in "
                        f"{path}; run the same command again to resume."
                    )
                    logger.warning("%s: %s: %s", item.id, kind, exc)
                    break
                records[item.id] = JudgementRecord(
                    id=item.id,
                    answer_sha256=answer_sha256(item.answer),
                    config_sha256=config_hash,
                    verdict=verdict_,
                    error=error,
                )
                if error:
                    errors += 1
                else:
                    done += 1
                save_judgements(Judgements(meta, records), path)

    if stop_message:
        raise JudgePassStoppedError(stop_message)
    return [
        f"wrote {path}: {done} judged, {skipped} skipped (already judged), "
        f"{errors} judge_error",
        *(
            ["judge_error answers are tried again when the command is repeated"]
            if errors
            else []
        ),
    ]


# ---------------------------------------------------------------------------
# Scoring: "answer passes" and the rates
# ---------------------------------------------------------------------------


def answer_passes(verdict_: JudgeVerdict, qtype: QuestionType) -> bool:
    """The main score. On-corpus: faithful, citations correct, relevant, and the answer
    does not say "not covered". Off-corpus: says "not covered" and claims nothing the
    evidence does not support (faithful)."""
    if qtype is QuestionType.OFF_CORPUS:
        return verdict_.says_not_covered and verdict_.faithful
    return (
        verdict_.faithful
        and verdict_.citations_correct
        and verdict_.relevant
        and not verdict_.says_not_covered
    )


RULE_PASS_STATUSES = frozenset({"ok", "not_covered"})


@dataclass(frozen=True)
class ScoredAnswer:
    """One answer with its verdict, score and the run's own measurements."""

    id: str
    type: QuestionType
    verdict: JudgeVerdict
    passes: bool
    rule_ok: bool
    first_token_ms: float
    total_ms: float


@dataclass(frozen=True)
class ScoredRun:
    run: GenRun
    judge_model: str
    config_sha256: str
    answers: tuple[ScoredAnswer, ...]


def score_run(
    run: GenRun,
    judgements: Judgements,
    judge_model: str,
    entries: Mapping[str, GoldenEntry],
) -> ScoredRun:
    """Join a run with its verdicts. Refuses a missing, failed or stale verdict."""
    config_hash = judge_config_sha256(judge_model)
    problems: list[str] = []
    answers: list[ScoredAnswer] = []
    for record in run.questions:
        judged = judgements.records.get(record.id)
        if judged is None:
            problems.append(f"{record.id}: no verdict")
        elif judged.verdict is None:
            problems.append(f"{record.id}: {judged.error or 'judge_error'}")
        elif judged.config_sha256 != config_hash:
            problems.append(f"{record.id}: judged with another judge config")
        elif judged.answer_sha256 != answer_sha256(record.answer):
            problems.append(f"{record.id}: the answer changed after it was judged")
        else:
            qtype = entries[record.id].type
            answers.append(
                ScoredAnswer(
                    id=record.id,
                    type=qtype,
                    verdict=judged.verdict,
                    passes=answer_passes(judged.verdict, qtype),
                    rule_ok=str(record.citation_check.get("status"))
                    in RULE_PASS_STATUSES,
                    first_token_ms=record.first_token_ms,
                    total_ms=record.total_ms,
                )
            )
    if problems:
        shown = "; ".join(problems[:8]) + (" ..." if len(problems) > 8 else "")
        raise JudgementsIncompleteError(
            f"run {run.name!r} cannot be scored, {len(problems)} problem(s): {shown}. "
            f"Run `judge --run {run.name}` again."
        )
    return ScoredRun(run, judge_model, config_hash, tuple(answers))


def load_scored_run(
    name: str,
    *,
    judge_model: str,
    golden_path: Path,
    gen_runs_dir: Path,
    judgements_dir: Path,
) -> ScoredRun:
    run, entries = _load_run_and_golden(name, gen_runs_dir, golden_path)
    path = judgements_path(judgements_dir, run.name, judge_model)
    if not path.is_file():
        raise JudgementsIncompleteError(
            f"no judgement file for run {name!r}: {path}. Run `judge --run {name}`."
        )
    return score_run(run, load_judgements(path), judge_model, entries)


def _rate(flags: Sequence[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def _percentiles(values: Sequence[float]) -> tuple[float, float] | None:
    if not values:
        return None
    median, p90 = np.percentile(values, [50, 90])
    return float(median), float(p90)


@dataclass(frozen=True)
class GroupRates:
    """Rates over one group of questions (on-corpus or off-corpus)."""

    n: int
    passes: float | None
    faithful: float | None
    citations_correct: float | None
    relevant: float | None
    says_not_covered: float | None
    citation_rule_ok: float | None


@dataclass(frozen=True)
class RunRates:
    """Everything the comparison report shows for one run.

    `on.says_not_covered` is the on-corpus false "not covered" rate; for the off-corpus
    group the same field is the correct "not covered" rate.
    """

    name: str
    n: int
    passes: float | None
    on: GroupRates
    off: GroupRates
    citation_rule_ok: float | None
    total_ms: tuple[float, float] | None
    first_token_ms: tuple[float, float] | None


def _group(answers: Sequence[ScoredAnswer]) -> GroupRates:
    return GroupRates(
        n=len(answers),
        passes=_rate([a.passes for a in answers]),
        faithful=_rate([a.verdict.faithful for a in answers]),
        citations_correct=_rate([a.verdict.citations_correct for a in answers]),
        relevant=_rate([a.verdict.relevant for a in answers]),
        says_not_covered=_rate([a.verdict.says_not_covered for a in answers]),
        citation_rule_ok=_rate([a.rule_ok for a in answers]),
    )


def run_rates(scored: ScoredRun) -> RunRates:
    on = [a for a in scored.answers if a.type is not QuestionType.OFF_CORPUS]
    off = [a for a in scored.answers if a.type is QuestionType.OFF_CORPUS]
    return RunRates(
        name=scored.run.name,
        n=len(scored.answers),
        passes=_rate([a.passes for a in scored.answers]),
        on=_group(on),
        off=_group(off),
        citation_rule_ok=_rate([a.rule_ok for a in scored.answers]),
        total_ms=_percentiles([a.total_ms for a in scored.answers]),
        first_token_ms=_percentiles([a.first_token_ms for a in scored.answers]),
    )


@dataclass(frozen=True)
class GenComparison:
    """B against A on "answer passes" over all questions, plus the rates of each."""

    a: ScoredRun
    b: ScoredRun
    rates_a: RunRates
    rates_b: RunRates
    paired: PairedScores
    verdict: Verdict


def compare_gen_runs(
    a: ScoredRun,
    b: ScoredRun,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> GenComparison:
    """Decision rule on "answer passes": paired, stratified bootstrap over all
    questions both runs answered (delta = B - A)."""
    if a.config_sha256 != b.config_sha256:
        raise RunError("the two runs were judged with different judge configs")
    ids_a = {x.id for x in a.answers}
    ids_b = {x.id for x in b.answers}
    if ids_a != ids_b:
        raise RunError(
            "the two runs answer different questions "
            f"({len(ids_a)} against {len(ids_b)}; "
            f"{len(ids_a ^ ids_b)} not in both)"
        )
    scores_a = {x.id: float(x.passes) for x in a.answers}
    scores_b = {x.id: float(x.passes) for x in b.answers}
    types = {x.id: x.type for x in a.answers}
    paired = paired_score_comparison(
        scores_a, scores_b, types, resamples=resamples, seed=seed
    )
    return GenComparison(
        a=a,
        b=b,
        rates_a=run_rates(a),
        rates_b=run_rates(b),
        paired=paired,
        verdict=verdict(paired),
    )


async def compare_command(
    name_a: str,
    name_b: str,
    *,
    judge_model: str,
    golden_path: Path,
    gen_runs_dir: Path,
    judgements_dir: Path,
) -> GenComparison:
    """Load two judged runs and compare them; refuses unjudged or failed ones."""
    scored = [
        load_scored_run(
            name,
            judge_model=judge_model,
            golden_path=golden_path,
            gen_runs_dir=gen_runs_dir,
            judgements_dir=judgements_dir,
        )
        for name in (name_a, name_b)
    ]
    return compare_gen_runs(scored[0], scored[1])


# ---------------------------------------------------------------------------
# Ratings (Claude's blind ratings) and agreement
# ---------------------------------------------------------------------------

AGREEMENT_CRITERIA: tuple[str, ...] = (*CRITERIA, "answer_passes")


@dataclass(frozen=True)
class Rating:
    """One rater's yes/no answers for one answer (`run`, `id`)."""

    run: str
    id: str
    faithful: bool
    citations_correct: bool
    relevant: bool
    says_not_covered: bool


def load_ratings(path: Path | str) -> list[Rating]:
    """Ratings JSONL: one object per line with `run`, `id` and the four criteria as
    booleans. Lines that start a `meta` object are skipped."""
    source = Path(path)
    ratings: list[Rating] = []
    seen: set[tuple[str, str]] = set()
    for number, line in enumerate(
        source.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            if isinstance(raw, dict) and "meta" in raw:
                continue
            values = {name: raw[name] for name in CRITERIA}
            if not all(isinstance(v, bool) for v in values.values()):
                raise TypeError("criteria must be true or false")
            rating = Rating(run=str(raw["run"]), id=str(raw["id"]), **values)
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise JudgementsFormatError(
                f"{source}: line {number}: {type(exc).__name__}: {exc}"
            ) from exc
        key = (rating.run, rating.id)
        if key in seen:
            raise JudgementsFormatError(
                f"{source}: line {number}: {rating.run}/{rating.id} rated twice"
            )
        seen.add(key)
        ratings.append(rating)
    if not ratings:
        raise JudgementsFormatError(f"{source}: no ratings")
    return ratings


@dataclass(frozen=True)
class Disagreement:
    """One criterion of one answer on which the ratings and the judge differ."""

    run: str
    id: str
    criterion: str
    rated: bool
    judged: bool


@dataclass(frozen=True)
class AgreementReport:
    """Kappa per criterion between the ratings and the judge verdicts."""

    n: int
    judge_model: str
    per_criterion: dict[str, KappaResult]
    n_off_corpus: int
    runs: tuple[str, ...]
    disagreements: tuple[Disagreement, ...] = ()


def agreement_command(
    ratings_path: Path,
    judgement_paths: Sequence[Path],
    *,
    golden_path: Path = DEFAULT_GOLDEN,
) -> AgreementReport:
    """Kappa per criterion over the rated answers.

    Each judgement file is joined to the ratings by `(run, id)`. Every rated answer
    needs a verdict. The extra row `answer_passes` applies the pass rule to both
    raters, using the question type from the golden set.
    """
    ratings = load_ratings(ratings_path)
    verdicts: dict[tuple[str, str], JudgeVerdict] = {}
    models: set[str] = set()
    for path in judgement_paths:
        judged = load_judgements(path)
        models.add(str(judged.meta.get("judge_model", "")))
        run_name = str(judged.meta.get("run", ""))
        for record in judged.records.values():
            if record.verdict is not None:
                verdicts[(run_name, record.id)] = record.verdict
    if len(models) > 1:
        raise RunError(f"judgement files come from different judges: {sorted(models)}")
    missing = [f"{r.run}/{r.id}" for r in ratings if (r.run, r.id) not in verdicts]
    if missing:
        raise JudgementsIncompleteError(
            f"{len(missing)} rated answer(s) have no judge verdict: "
            + ", ".join(missing[:8])
        )
    types = {e.id: e.type for e in load_golden(golden_path)}
    per: dict[str, list[tuple[bool, bool]]] = {name: [] for name in AGREEMENT_CRITERIA}
    off_corpus = 0
    for rating in ratings:
        judged_verdict = verdicts[(rating.run, rating.id)]
        for name in CRITERIA:
            per[name].append(
                (bool(getattr(rating, name)), bool(getattr(judged_verdict, name)))
            )
        qtype = types.get(rating.id)
        if qtype is None:
            raise RunError(f"rated question {rating.id!r} is not in {golden_path}")
        off_corpus += qtype is QuestionType.OFF_CORPUS
        rated_verdict = JudgeVerdict(
            faithful=rating.faithful,
            citations_correct=rating.citations_correct,
            relevant=rating.relevant,
            says_not_covered=rating.says_not_covered,
            unsupported_claims=[],
            reason="",
        )
        per["answer_passes"].append(
            (
                answer_passes(rated_verdict, qtype),
                answer_passes(judged_verdict, qtype),
            )
        )
    # Every list in `per` follows the order of `ratings`.
    disagreements = tuple(
        Disagreement(rating.run, rating.id, name, *per[name][index])
        for index, rating in enumerate(ratings)
        for name in AGREEMENT_CRITERIA
        if per[name][index][0] != per[name][index][1]
    )
    return AgreementReport(
        n=len(ratings),
        judge_model=next(iter(models)) if models else "",
        per_criterion={
            name: cohen_kappa([x for x, _ in pairs], [y for _, y in pairs])
            for name, pairs in per.items()
        },
        n_off_corpus=off_corpus,
        runs=tuple(sorted({r.run for r in ratings})),
        disagreements=disagreements,
    )


# ---------------------------------------------------------------------------
# Stability: judge a seeded sample twice
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StabilityOptions:
    run: str
    sample: int = STABILITY_SAMPLE
    seed: int = STABILITY_SEED
    judge_model: str = DEFAULT_JUDGE_MODEL
    golden_path: Path = DEFAULT_GOLDEN
    runs_dir: Path = DEFAULT_RUNS_DIR
    gen_runs_dir: Path = DEFAULT_GEN_RUNS_DIR
    judgements_dir: Path = DEFAULT_JUDGEMENTS_DIR


@dataclass(frozen=True)
class StabilityReport:
    """Share of identical verdicts between the stored pass and a second pass."""

    run: str
    judge_model: str
    sample_ids: tuple[str, ...]
    seed: int
    per_criterion: dict[str, RepeatResult]
    all_identical: RepeatResult
    errors: int


def pick_sample(ids: Sequence[str], size: int, seed: int) -> list[str]:
    """A seeded sample, in sorted order (the same ids for the same inputs)."""
    pool = sorted(ids)
    return sorted(random.Random(seed).sample(pool, min(size, len(pool))))  # nosec B311 - seeded sample, not security use


async def stability_command(
    options: StabilityOptions, services: JudgeServices
) -> StabilityReport:
    """Judge a seeded sample of an already judged run again and compare.

    The stored judgement file is not changed. Needs a finished pass of the same judge.
    """
    run, entries = _load_run_and_golden(
        options.run, options.gen_runs_dir, options.golden_path
    )
    path = judgements_path(options.judgements_dir, run.name, options.judge_model)
    if not path.is_file():
        raise JudgementsIncompleteError(
            f"no judgement file for run {run.name!r}: {path}. Run `judge` first."
        )
    scored = score_run(run, load_judgements(path), options.judge_model, entries)
    stored = {a.id: a.verdict for a in scored.answers}
    ids = pick_sample(list(stored), options.sample, options.seed)
    answers = _select_answers(run, ids)
    items = await build_judge_items(
        run,
        entries,
        answers,
        services,
        runs_dir=options.runs_dir,
        golden_path=options.golden_path,
    )
    pacer = _Pacer(services)
    again: dict[str, JudgeVerdict] = {}
    errors = 0
    async with services.judge_factory(options.judge_model) as judge:
        for item in items:
            try:
                verdict_, _ = await judge_item(judge, item, pacer)
            except Exception as exc:
                raise JudgePassStoppedError(
                    f"stability stopped at {item.id} after {len(again)} verdict(s): "
                    f"{type(exc).__name__}"
                ) from exc
            if verdict_ is None:
                errors += 1
            else:
                again[item.id] = verdict_
    common = [i for i in ids if i in again]
    per = {
        name: repeat_agreement(
            [bool(getattr(stored[i], name)) for i in common],
            [bool(getattr(again[i], name)) for i in common],
        )
        for name in CRITERIA
    }
    same = [
        all(getattr(stored[i], n) == getattr(again[i], n) for n in CRITERIA)
        for i in common
    ]
    identical = RepeatResult(len(common), sum(same))
    return StabilityReport(
        run=run.name,
        judge_model=options.judge_model,
        sample_ids=tuple(ids),
        seed=options.seed,
        per_criterion=per,
        all_identical=identical,
        errors=errors,
    )


__all__ = [
    "AGREEMENT_CRITERIA",
    "CRITERIA",
    "DEFAULT_JUDGE_MODEL",
    "JUDGE_PROMPT_TEMPLATE",
    "JUDGE_RUBRIC",
    "AgreementReport",
    "Disagreement",
    "GenComparison",
    "JudgeOptions",
    "JudgePassStoppedError",
    "JudgeServices",
    "JudgeVerdict",
    "JudgementsFormatError",
    "JudgementsIncompleteError",
    "Rating",
    "ScoredRun",
    "StabilityOptions",
    "StabilityReport",
    "agreement_command",
    "answer_passes",
    "compare_command",
    "compare_gen_runs",
    "judge_command",
    "judge_config_sha256",
    "load_judgements",
    "load_ratings",
    "render_judge_prompt",
    "score_run",
    "stability_command",
]
