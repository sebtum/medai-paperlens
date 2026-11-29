"""LangSmith experiment for the retrieval evaluation (ADR-0024).

`run_experiment` hands the same retrieval target (`retrieve_ranked`) to LangSmith's
`aevaluate`, together with thin evaluator adapters over the pure metric functions in
`app.evaluation.metrics`. The adapters add no maths of their own: they rebuild the hits
and labels from the example, call the metric function and return the number.

- Experiments run at one fixed k = 5. The threshold follows the run's score kind:
  0.6 for cosine scores (`EXPERIMENT_THRESHOLD`), 0 for reranked and hybrid runs
  (`RERANK_THRESHOLD`; their scores are not cosine). Curves and k-sweeps are local only.
- The experiment metadata holds the run config (R3/R4): config, golden sha256, git hash,
  chunk count, k, threshold.
- Every target or evaluator error is recorded in a `ScoreBook` and re-raised. LangSmith
  logs and swallows such errors by default, so `run_experiment` checks the book after
  the experiment and fails loudly (R5).
- The adapters also record each score they computed. `check_against_local` compares
  those with the scores of the local path for the same run and raises on any
  difference.

`upload_command` puts an already judged generation run into LangSmith, only for
browsing (Phase 11, T18). It syncs the golden set, then runs one experiment whose
target returns the stored answer and whose evaluators return the stored verdicts. It
calls no generator, judge or Qdrant. Uploaded: question ids and questions (with the
golden dataset), the stored answers, the verdict scores and chosen run metadata; never
chunk text, judge reasons or model reasoning. Every local check runs before the first
LangSmith call. The same `ScoreBook` rule applies, and the book also collects the
errors of the client's background upload.

`aevaluate` is injected (`aevaluate_fn`), so tests need no LangSmith account or network.
This module imports no `langsmith` code.
"""

from __future__ import annotations

import functools
import logging
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from qdrant_client import AsyncQdrantClient

from app.evaluation.compare import (
    Cutoff,
    Metric,
    RunMeta,
    RunRecord,
    default_threshold,
    question_scores,
)
from app.evaluation.golden import GoldenEntry, QuestionType
from app.evaluation.langsmith_sync import (
    DATASET_NAME,
    GitRunner,
    LangSmithClient,
    prepare_committed_golden,
    sync_golden,
)
from app.evaluation.metrics import (
    RankedHit,
    is_empty,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from app.evaluation.target import (
    RankedResult,
    RetrievalConfig,
    RewriteCache,
    retrieve_ranked,
)
from app.llm.base import LlmProvider
from app.retrieval.embedding import EmbeddingProvider
from app.retrieval.rerank import Reranker

if TYPE_CHECKING:
    # `judge` imports `runner`, which imports this module: at run time the upload
    # imports `judge` inside its functions.
    from app.evaluation.judge import ScoredRun

logger = logging.getLogger(__name__)

EXPERIMENT_K = 5
EXPERIMENT_THRESHOLD = 0.6
SCORE_TOLERANCE = 1e-9

NO_RESULT_KEY = "no_result_off_corpus"
EMPTY_KEY = "empty_on_corpus"

AevaluateFn = Callable[..., Awaitable[Any]]
"""`langsmith.aevaluate`; only the keyword arguments used below are relied on."""


class ExperimentError(RuntimeError):
    """The experiment hit an error in the target or an evaluator."""


class ExperimentMismatchError(ExperimentError):
    """The experiment's scores differ from the local path's scores for the same run."""


def metric_key(metric: str, k: int) -> str:
    """Feedback key of a ranking metric, e.g. `ndcg@5`."""
    return f"{metric}@{k}"


# ---------------------------------------------------------------------------
# Wire format: what the target returns and the evaluators read
# ---------------------------------------------------------------------------


def result_to_outputs(result: RankedResult) -> dict[str, Any]:
    """Target outputs: the query used and the ranked hits as plain lists (JSON-safe)."""
    return {
        "query": result.query,
        "rerank_ms": result.rerank_ms,
        "hits": [
            [h.paper_id, h.section, h.chunk_index, h.chunk_type, h.score]
            for h in result.hits
        ],
    }


def hits_from_outputs(outputs: Mapping[str, Any]) -> list[RankedHit]:
    """Rebuild the ranked hits from target outputs; a malformed hit raises."""
    raw_hits = outputs.get("hits")
    if not isinstance(raw_hits, list):
        raise ExperimentError("target outputs have no 'hits' list")
    hits: list[RankedHit] = []
    for position, raw in enumerate(raw_hits):
        if not isinstance(raw, (list, tuple)) or len(raw) != 5:
            raise ExperimentError(f"hits[{position}] is not a 5-field hit: {raw!r}")
        paper_id, section, chunk_index, chunk_type, score = raw
        hits.append(
            RankedHit(
                paper_id=str(paper_id),
                section=str(section),
                chunk_index=int(chunk_index),
                chunk_type=str(chunk_type),
                score=float(score),
            )
        )
    return hits


def labels_from_reference(
    reference_outputs: Mapping[str, Any],
) -> dict[tuple[str, str], int]:
    """`{(paper_id, section): grade}` from the example's reference outputs."""
    return {
        (str(item["paper_id"]), str(item["section"])): int(item["grade"])
        for item in reference_outputs.get("relevant", [])
    }


def _is_off_corpus(reference_outputs: Mapping[str, Any]) -> bool:
    return reference_outputs.get("type") == QuestionType.OFF_CORPUS.value


# ---------------------------------------------------------------------------
# Score book and evaluator adapters
# ---------------------------------------------------------------------------


@dataclass
class ScoreBook:
    """What the experiment computed: `scores[key][question id]`, and every error."""

    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def record(self, key: str, question_id: str, score: float) -> None:
        self.scores.setdefault(key, {})[question_id] = score

    def fail(self, where: str, exc: Exception) -> None:
        self.failures.append(f"{where}: {type(exc).__name__}: {exc}")


NOT_APPLICABLE: dict[str, Any] = {"results": []}
"""Evaluator result that writes no feedback (used for the other question kind)."""

_Evaluator = Callable[..., dict[str, Any]]
_RankingFunction = Callable[
    [Sequence[RankedHit], Mapping[tuple[str, str], int], int, float], float
]


def _guarded(book: ScoreBook, name: str, function: _Evaluator) -> _Evaluator:
    """Record an evaluator error in the book before re-raising it.

    `functools.wraps` keeps the parameter names (`inputs`, `outputs`,
    `reference_outputs`), which LangSmith reads to decide what to pass in.
    """

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return function(*args, **kwargs)
        except Exception as exc:
            book.fail(f"evaluator {name}", exc)
            raise

    return wrapper


def make_evaluators(
    book: ScoreBook, *, k: int = EXPERIMENT_K, threshold: float = EXPERIMENT_THRESHOLD
) -> list[_Evaluator]:
    """Thin evaluator adapters over the T1 metric functions.

    Ranking metrics (recall, MRR, nDCG) apply to on-corpus questions only. The empty
    on-corpus rate and the off-corpus no-result rate are 0/1 scores per question, so the
    experiment's mean is the rate. A question of the other kind gets no feedback.
    """

    def ranking_adapter(metric: str, function: _RankingFunction) -> _Evaluator:
        key = metric_key(metric, k)

        def evaluator(
            inputs: dict[str, Any],
            outputs: dict[str, Any],
            reference_outputs: dict[str, Any],
        ) -> dict[str, Any]:
            if _is_off_corpus(reference_outputs):
                return NOT_APPLICABLE
            score = function(
                hits_from_outputs(outputs),
                labels_from_reference(reference_outputs),
                k,
                threshold,
            )
            book.record(key, str(inputs["id"]), score)
            return {"key": key, "score": score}

        return _guarded(book, key, evaluator)

    def empty_adapter(key: str, *, off_corpus: bool) -> _Evaluator:
        def evaluator(
            inputs: dict[str, Any],
            outputs: dict[str, Any],
            reference_outputs: dict[str, Any],
        ) -> dict[str, Any]:
            if _is_off_corpus(reference_outputs) is not off_corpus:
                return NOT_APPLICABLE
            score = 1.0 if is_empty(hits_from_outputs(outputs), threshold) else 0.0
            book.record(key, str(inputs["id"]), score)
            return {"key": key, "score": score}

        return _guarded(book, key, evaluator)

    return [
        ranking_adapter("recall", recall_at_k),
        ranking_adapter("mrr", mrr_at_k),
        ranking_adapter("ndcg", ndcg_at_k),
        empty_adapter(EMPTY_KEY, off_corpus=False),
        empty_adapter(NO_RESULT_KEY, off_corpus=True),
    ]


# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------


def make_target(
    entries: Sequence[GoldenEntry],
    config: RetrievalConfig,
    book: ScoreBook,
    *,
    embedder: EmbeddingProvider,
    client: AsyncQdrantClient,
    cache: RewriteCache | None,
    llm: LlmProvider | None,
    reranker: Reranker | None = None,
) -> Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]:
    """The async target `aevaluate` calls once per example.

    The example's `inputs` are `{id, question}`. The entry comes from the local golden
    file by id; a question text that differs from the dataset's means the dataset is
    stale, which raises instead of scoring the wrong question.
    """
    by_id = {entry.id: entry for entry in entries}

    async def target(inputs: dict[str, Any]) -> dict[str, Any]:
        question_id = str(inputs.get("id", ""))
        try:
            entry = by_id.get(question_id)
            if entry is None:
                raise ExperimentError(
                    f"dataset example {question_id!r} is not in the local golden file"
                )
            if entry.question != inputs.get("question"):
                raise ExperimentError(
                    f"dataset question for {question_id} differs from the local "
                    "golden file; run scripts.sync_golden"
                )
            result = await retrieve_ranked(
                entry,
                config,
                embedder=embedder,
                client=client,
                cache=cache,
                llm=llm,
                reranker=reranker,
            )
        except Exception as exc:
            book.fail(f"target {question_id or '<no id>'}", exc)
            raise
        return result_to_outputs(result)

    return target


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------


def experiment_metadata(
    meta: RunMeta, *, k: int = EXPERIMENT_K, threshold: float = EXPERIMENT_THRESHOLD
) -> dict[str, Any]:
    """Experiment metadata = the run config (R3) plus golden and code version."""
    return {
        "run_name": meta.name,
        "score_kind": meta.score_kind,
        "config": dict(meta.config),
        "golden_sha256": meta.golden_sha256,
        "git_hash": meta.git_hash,
        "chunk_count": meta.chunk_count,
        "k": k,
        "threshold": threshold,
    }


def experiment_prefix(meta: RunMeta) -> str:
    return f"retrieval-{meta.name}"


@dataclass(frozen=True)
class ExperimentOutcome:
    """Per-question scores the evaluators computed, keyed by feedback key."""

    scores: dict[str, dict[str, float]]


async def run_experiment(
    entries: Sequence[GoldenEntry],
    config: RetrievalConfig,
    meta: RunMeta,
    *,
    embedder: EmbeddingProvider,
    client: AsyncQdrantClient,
    cache: RewriteCache | None,
    llm: LlmProvider | None,
    aevaluate_fn: AevaluateFn,
    dataset_name: str = DATASET_NAME,
    k: int = EXPERIMENT_K,
    threshold: float | None = None,
    reranker: Reranker | None = None,
) -> ExperimentOutcome:
    """Run one LangSmith experiment (`aevaluate`) for `config` at (k, threshold).

    Without `threshold` it follows the run's score kind (`default_threshold`): 0.6 for
    cosine runs, 0 for reranked and hybrid runs.

    Raises `ExperimentError` if the target or any evaluator failed, including errors
    LangSmith would only have logged.
    """
    if threshold is None:
        threshold = default_threshold(meta)
    book = ScoreBook()
    target = make_target(
        entries,
        config,
        book,
        embedder=embedder,
        client=client,
        cache=cache,
        llm=llm,
        reranker=reranker,
    )
    evaluators = make_evaluators(book, k=k, threshold=threshold)
    try:
        await aevaluate_fn(
            target,
            data=dataset_name,
            evaluators=evaluators,
            metadata=experiment_metadata(meta, k=k, threshold=threshold),
            experiment_prefix=experiment_prefix(meta),
            description=(
                f"Retrieval eval run {meta.name} at k={k}, t={threshold} "
                "(golden set LLM-labelled (Claude), not human-verified)"
            ),
            max_concurrency=1,
        )
    except Exception as exc:
        book.fail("aevaluate", exc)
    _raise_on_failures(book)
    return ExperimentOutcome(scores=book.scores)


def _raise_on_failures(book: ScoreBook) -> None:
    """Raise `ExperimentError` listing every error the book recorded."""
    if book.failures:
        raise ExperimentError(
            f"{len(book.failures)} experiment error(s):\n"
            + "\n".join(f"- {line}" for line in book.failures)
        )


# ---------------------------------------------------------------------------
# Local cross-check
# ---------------------------------------------------------------------------


def local_experiment_scores(
    run: RunRecord,
    golden: Sequence[GoldenEntry],
    *,
    k: int = EXPERIMENT_K,
    threshold: float | None = None,
) -> dict[str, dict[str, float]]:
    """The scores the evaluators should produce, computed by the local path.

    Without `threshold` it follows the run's score kind, like `run_experiment`.
    """
    if threshold is None:
        threshold = default_threshold(run.meta)
    cutoff = Cutoff(k, threshold)
    expected: dict[str, dict[str, float]] = {}
    metrics: tuple[Metric, ...] = ("recall", "mrr", "ndcg")
    for metric in metrics:
        expected[metric_key(metric, k)] = question_scores(
            run, golden, metric=metric, cutoff=cutoff
        )
    types = {entry.id: entry.type for entry in golden}
    empty: dict[str, float] = {}
    no_result: dict[str, float] = {}
    for question in run.questions:
        flag = 1.0 if is_empty(question.hits, threshold) else 0.0
        if types[question.id] is QuestionType.OFF_CORPUS:
            no_result[question.id] = flag
        else:
            empty[question.id] = flag
    expected[EMPTY_KEY] = empty
    expected[NO_RESULT_KEY] = no_result
    return expected


def check_against_local(
    outcome: ExperimentOutcome, expected: Mapping[str, Mapping[str, float]]
) -> None:
    """Raise `ExperimentMismatchError` listing each score that differs or is missing."""
    problems: list[str] = []
    for key, per_question in expected.items():
        got = outcome.scores.get(key, {})
        for question_id, value in per_question.items():
            if question_id not in got:
                problems.append(f"{key} {question_id}: no experiment score")
            elif abs(got[question_id] - value) > SCORE_TOLERANCE:
                problems.append(
                    f"{key} {question_id}: experiment {got[question_id]:.6f}, "
                    f"local {value:.6f}"
                )
        for question_id in got.keys() - per_question.keys():
            problems.append(f"{key} {question_id}: experiment score without local one")
    if problems:
        raise ExperimentMismatchError(
            f"{len(problems)} score(s) differ between experiment and local run:\n"
            + "\n".join(f"- {line}" for line in problems)
        )


# ---------------------------------------------------------------------------
# Generation: upload of an already judged run
# ---------------------------------------------------------------------------

ANSWER_PASSES_KEY = "answer_passes"
"""Feedback key of the main score; the other keys are the judge's criteria."""

_GENERATOR_KEYS = ("provider", "model", "think", "num_ctx", "seed", "num_predict")
_PROMPT_KEYS = ("name", "sha256")
_RETRIEVAL_KEYS = ("run", "golden_sha256", "collection", "top_k", "score_kind")
_RUN_KEYS = (
    "evidence_budget_tokens",
    "answer_format",
    "reference_rule_version",
    "question_count",
)

UploadErrorCallback = Callable[[Exception], None]


class UploadClient(LangSmithClient, Protocol):
    """The sync's slice of `langsmith.Client`, plus `flush` for queued uploads."""

    def flush(self) -> None: ...


@dataclass(frozen=True)
class UploadOptions:
    run: str
    judge_model: str
    golden_path: Path
    papers_dir: Path
    gen_runs_dir: Path
    judgements_dir: Path
    dataset_name: str = DATASET_NAME


@dataclass(frozen=True)
class UploadServices:
    """Everything the upload touches besides the files it reads; fakes in tests.

    `client_factory` receives the function the client has to call when its background
    upload fails.
    """

    client_factory: Callable[[UploadErrorCallback], UploadClient]
    aevaluate_factory: Callable[[], AevaluateFn]
    git: GitRunner


@dataclass(frozen=True)
class StoredRow:
    """One judged answer: the golden question, the stored answer and its scores."""

    question: str
    answer: str
    scores: Mapping[str, float]


def upload_score_keys() -> tuple[str, ...]:
    """The feedback keys of an uploaded run: each criterion, then "answer passes"."""
    from app.evaluation.judge import CRITERIA

    return (*CRITERIA, ANSWER_PASSES_KEY)


def stored_rows(
    scored: ScoredRun, entries: Sequence[GoldenEntry]
) -> dict[str, StoredRow]:
    """One row per golden question, keyed by id, in golden order.

    `scored` already holds a current verdict for every answer of the run. Raises
    `ExperimentError` unless the run answers every golden question exactly once: the
    experiment runs over the whole dataset.
    """
    from app.evaluation.judge import CRITERIA

    name = scored.run.name
    answers = {record.id: record.answer for record in scored.run.questions}
    if len(answers) != len(scored.run.questions):
        raise ExperimentError(f"run {name!r} repeats question ids")
    missing = [entry.id for entry in entries if entry.id not in answers]
    if missing:
        shown = ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")
        raise ExperimentError(
            f"run {name!r} is partial: no answer for {len(missing)} of "
            f"{len(entries)} golden questions ({shown}). Only a complete run can be "
            "uploaded."
        )
    judged = {answer.id: answer for answer in scored.answers}
    rows: dict[str, StoredRow] = {}
    for entry in entries:
        result = judged[entry.id]
        scores = {key: float(getattr(result.verdict, key)) for key in CRITERIA}
        scores[ANSWER_PASSES_KEY] = float(result.passes)
        rows[entry.id] = StoredRow(entry.question, answers[entry.id], scores)
    return rows


def make_stored_answer_target(
    rows: Mapping[str, StoredRow], book: ScoreBook
) -> Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]:
    """The async target: the stored answer of the example's question, nothing else.

    Like the retrieval target, it raises for a dataset that differs from the local
    golden file.
    """

    async def target(inputs: dict[str, Any]) -> dict[str, Any]:
        question_id = str(inputs.get("id", ""))
        try:
            row = rows.get(question_id)
            if row is None:
                raise ExperimentError(
                    f"dataset example {question_id!r} is not in the local golden file"
                )
            if row.question != inputs.get("question"):
                raise ExperimentError(
                    f"dataset question for {question_id} differs from the local "
                    "golden file; run scripts.sync_golden"
                )
        except Exception as exc:
            book.fail(f"target {question_id or '<no id>'}", exc)
            raise
        return {"answer": row.answer}

    return target


def make_stored_verdict_evaluators(
    rows: Mapping[str, StoredRow], book: ScoreBook
) -> list[_Evaluator]:
    """One evaluator per feedback key; each returns the question's stored score.

    A score is only attached to the answer that was judged: other outputs raise.
    """

    def adapter(key: str) -> _Evaluator:
        def evaluator(
            inputs: dict[str, Any], outputs: dict[str, Any]
        ) -> dict[str, Any]:
            question_id = str(inputs["id"])
            row = rows[question_id]
            if outputs.get("answer") != row.answer:
                raise ExperimentError(
                    f"{question_id}: the outputs are not the judged answer"
                )
            score = row.scores[key]
            book.record(key, question_id, score)
            return {"key": key, "score": score}

        evaluator.__name__ = key  # the name LangSmith shows for the evaluator
        return _guarded(book, key, evaluator)

    return [adapter(key) for key in upload_score_keys()]


def _pick(source: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    return {key: source[key] for key in keys if key in source}


def upload_metadata(
    scored: ScoredRun, golden_sha: str, git_hash: str
) -> dict[str, Any]:
    """Experiment metadata: chosen fields of the run and the judge.

    Only listed fields are copied, so a new run field is not uploaded by accident.
    """
    from app.evaluation.judge import JUDGE_NOTE

    meta = scored.run.meta
    return {
        "run_name": scored.run.name,
        "run_created_utc": meta.get("created_utc"),
        "run_git_version": meta.get("git_version"),
        "generator": _pick(meta.get("generator", {}), _GENERATOR_KEYS),
        "prompt": _pick(meta.get("prompt", {}), _PROMPT_KEYS),
        "retrieval": _pick(meta.get("retrieval", {}), _RETRIEVAL_KEYS),
        **_pick(meta, _RUN_KEYS),
        "judge_model": scored.judge_model,
        "judge_config_sha256": scored.config_sha256,
        "golden_sha256": golden_sha,
        "git_hash": git_hash,
        "note": JUDGE_NOTE,
    }


async def upload_command(options: UploadOptions, services: UploadServices) -> list[str]:
    """Sync the golden set, then upload one judged run as one experiment.

    Needs `LANGSMITH_API_KEY`. The run, its verdicts and the golden file are checked
    before the client is created, so a refused run writes nothing. Raises when the
    sync, the target, an evaluator or the upload fails, or when a question did not
    get its stored scores. Returns the lines to print.
    """
    if not os.getenv("LANGSMITH_API_KEY", "").strip():
        raise ExperimentError(
            "LANGSMITH_API_KEY is not set. Set it in the environment or .env "
            "(see .env.example) to upload a run. Nothing was synced or uploaded."
        )
    from app.evaluation.judge import load_scored_run

    scored = load_scored_run(
        options.run,
        judge_model=options.judge_model,
        golden_path=options.golden_path,
        gen_runs_dir=options.gen_runs_dir,
        judgements_dir=options.judgements_dir,
    )
    golden = prepare_committed_golden(
        options.golden_path, options.papers_dir, services.git
    )
    rows = stored_rows(scored, golden.entries)

    book = ScoreBook()
    client = services.client_factory(functools.partial(book.fail, "background upload"))
    sync = sync_golden(
        client,
        golden.entries,
        golden.sha256,
        golden.git_hash,
        dataset_name=options.dataset_name,
    )
    logger.info("%s", sync.summary())
    try:
        await services.aevaluate_factory()(
            make_stored_answer_target(rows, book),
            data=options.dataset_name,
            evaluators=make_stored_verdict_evaluators(rows, book),
            metadata=upload_metadata(scored, golden.sha256, golden.git_hash),
            experiment_prefix=f"generation-{scored.run.name}",
            description=(
                f"Stored answers of generation run {scored.run.name} with the stored "
                f"verdicts of {scored.judge_model}; nothing generated or judged again. "
                "The judge is an LLM and the golden set is LLM-labelled (Claude), not "
                "human-verified."
            ),
            max_concurrency=1,
            client=client,
        )
        client.flush()  # so background upload errors are in the book before the check
    except Exception as exc:
        book.fail("experiment", exc)
    _raise_on_failures(book)
    check_against_local(
        ExperimentOutcome(scores=book.scores),
        {
            key: {question_id: row.scores[key] for question_id, row in rows.items()}
            for key in upload_score_keys()
        },
    )
    return [
        sync.summary(),
        f"LangSmith experiment finished: {len(rows)} stored answers of run "
        f"{scored.run.name!r} with the stored verdicts of {scored.judge_model}.",
    ]
