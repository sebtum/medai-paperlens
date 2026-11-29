"""Agreement between two raters on yes/no criteria (Phase 11, T6).

Used to check the Gemini judge against Claude's blind ratings, and to measure how often
the judge repeats itself. Pure functions, no network.

Cohen's kappa is the agreement of two raters after removing the agreement expected by
chance: 1 is perfect, 0 is chance level, below 0 is worse than chance. It is undefined
when one rater gives the same answer for every item (there is nothing to compare), and
then it is reported as undefined, never as 0. The raw agreement (share of identical
answers) is always reported next to it.

The range is a bootstrap 95 % percentile range: items are resampled with replacement
(1000 resamples, `numpy.random.default_rng(0)`). A resample in which one rater is
constant has no kappa and is skipped; the count of usable resamples is reported.

The second half of the module (T10) prepares Claude's blind ratings, the other rater:

- `sample_command` picks the 40 calibration answers (stratified by question type, each
  from one run in turn) and writes ids and hashes only, never answer text. It reads
  no judgement file, so the choice cannot depend on what a judge said.
- `rate_sheet_command` writes a sheet for the rater (rubric, question, numbered
  evidence, answer; nothing that names the run, model, prompt or question type) and a
  key, both to a folder outside the repository: the sheet holds chunk text.
- `rate_import_command` checks the rater's raw answers and writes the ratings file
  that `judge.load_ratings` reads.

`judge.py` imports this module, so the judge pieces used by the sheet (the rubric, the
evidence builder) are imported inside the functions that need them.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from app.evaluation.generation import DEFAULT_GEN_RUNS_DIR, load_gen_run
from app.evaluation.golden import QUOTAS, QuestionType, golden_sha256, load_golden
from app.evaluation.runner import (
    DEFAULT_GOLDEN,
    DEFAULT_RUNS_DIR,
    EVAL_DIR,
    REPO_ROOT,
    RunError,
)

if TYPE_CHECKING:
    from app.evaluation.judge import JudgeItem, JudgeServices

DEFAULT_RESAMPLES = 1000
DEFAULT_SEED = 0
CI_LEVELS = (2.5, 97.5)
MIN_USABLE_SHARE = 0.5
"""A range needs at least this share of usable resamples, else it is not reported."""


@dataclass(frozen=True)
class KappaResult:
    """Agreement of two raters on one yes/no criterion.

    `kappa` is `None` when undefined (one rater constant, or no items); `undefined`
    then says why. `lo` and `hi` are `None` when kappa is undefined or too few
    resamples were usable.
    """

    n: int
    agreement: float | None
    kappa: float | None
    lo: float | None
    hi: float | None
    usable_resamples: int
    undefined: str | None = None


def _kappas(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Kappa per row of two boolean matrices; NaN where a rater is constant."""
    po = (a == b).mean(axis=1)
    pa, pb = a.mean(axis=1), b.mean(axis=1)
    pe = pa * pb + (1 - pa) * (1 - pb)
    constant = (pa == 0) | (pa == 1) | (pb == 0) | (pb == 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = (po - pe) / (1 - pe)
    return np.where(constant, np.nan, kappa)


def cohen_kappa(
    a: Sequence[bool],
    b: Sequence[bool],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> KappaResult:
    """Cohen's kappa for two yes/no raters, with a bootstrap 95 % range."""
    if len(a) != len(b):
        raise ValueError(f"raters must rate the same items ({len(a)} != {len(b)})")
    n = len(a)
    if n == 0:
        return KappaResult(0, None, None, None, None, 0, "no items")
    first = np.asarray(a, dtype=bool)
    second = np.asarray(b, dtype=bool)
    agreement = float((first == second).mean())
    point = float(_kappas(first[None, :], second[None, :])[0])
    if np.isnan(point):
        which = (
            "both raters"
            if first.min() == first.max() and second.min() == second.max()
            else "one rater"
        )
        return KappaResult(
            n,
            agreement,
            None,
            None,
            None,
            0,
            f"{which} gave the same answer for every item",
        )
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(resamples, n))
    boot = _kappas(first[indices], second[indices])
    usable = boot[~np.isnan(boot)]
    if len(usable) < MIN_USABLE_SHARE * resamples:
        return KappaResult(n, agreement, point, None, None, len(usable))
    lo, hi = np.percentile(usable, CI_LEVELS)
    return KappaResult(n, agreement, point, float(lo), float(hi), len(usable))


@dataclass(frozen=True)
class RepeatResult:
    """Share of identical answers between two passes of the same rater."""

    n: int
    identical: int

    @property
    def share(self) -> float | None:
        return self.identical / self.n if self.n else None


def repeat_agreement(a: Sequence[bool], b: Sequence[bool]) -> RepeatResult:
    """How many of the paired answers are the same (used for the stability check)."""
    if len(a) != len(b):
        raise ValueError(f"passes must cover the same items ({len(a)} != {len(b)})")
    return RepeatResult(len(a), sum(x == y for x, y in zip(a, b, strict=True)))


# ---------------------------------------------------------------------------
# Calibration sample (Phase 11, T10)
# ---------------------------------------------------------------------------

DEFAULT_SAMPLE_PATH = EVAL_DIR / "calibration_sample.json"
DEFAULT_RATINGS_PATH = EVAL_DIR / "ratings" / "claude.jsonl"
DEFAULT_SAMPLE_RUNS: tuple[str, ...] = (
    "v1_qwen3-0.6b",
    "v2_qwen3-0.6b",
    "v2_qwen3-1.7b",
)
DEFAULT_SAMPLE_SIZE = 40
DEFAULT_SAMPLE_SEED = 0
SAMPLE_VERSION = 1
SAMPLE_NOTE = (
    "Ids and hashes only, no answer text. The questions come from the golden set, "
    "which is LLM-labelled (Claude), not human-verified. Picked before any judge saw "
    "a full-run answer."
)
RATING_CRITERIA: tuple[str, ...] = (
    "faithful",
    "citations_correct",
    "relevant",
    "says_not_covered",
)
"""Same names and order as `judge.CRITERIA` (a test pins this)."""
NOTE_MAX_CHARS = 200
RATER_NOTE = (
    "Ratings by Claude (an LLM), written blind: the rater saw only the question, the "
    "evidence and the answer, not the run, the model, the prompt or any judge verdict. "
    "No human rater is involved. The golden set is LLM-labelled, not human-verified."
)


class SampleFormatError(RunError):
    """A calibration sample file is unreadable or does not match its runs."""


class RatingsImportError(RunError):
    """The raw ratings do not match the key or the rules."""


def allocate_by_type(size: int) -> dict[QuestionType, int]:
    """How many questions of each type, by the golden quotas (largest remainder).

    Each type gets `size * quota / total` rounded down; the questions still missing go
    to the types with the largest remainder, ties in `QUOTAS` order. With the Phase 9
    quotas and size 40 this is factual 6, paraphrased 6, cross_paper 5, table 5,
    multi_section 6, off_corpus 12 (28 on-corpus, 12 off-corpus).
    """
    total = sum(QUOTAS.values())
    if not 0 < size <= total:
        raise RunError(f"sample size must be between 1 and {total}, not {size}")
    counts = {t: size * q // total for t, q in QUOTAS.items()}
    order = sorted(
        QUOTAS,
        key=lambda t: (-(size * QUOTAS[t] % total), list(QUOTAS).index(t)),
    )
    for qtype in order[: size - sum(counts.values())]:
        counts[qtype] += 1
    return counts


def _sha256(text: str) -> str:
    from app.evaluation.judge import answer_sha256

    return answer_sha256(text)


@dataclass(frozen=True)
class SampleEntry:
    """One calibration answer: the question id, the run it comes from, its hash."""

    id: str
    run: str
    answer_sha256: str


@dataclass(frozen=True)
class CalibrationSample:
    meta: dict[str, Any]
    entries: tuple[SampleEntry, ...]


@dataclass(frozen=True)
class SampleOptions:
    runs: tuple[str, ...] = DEFAULT_SAMPLE_RUNS
    size: int = DEFAULT_SAMPLE_SIZE
    seed: int = DEFAULT_SAMPLE_SEED
    out: Path = DEFAULT_SAMPLE_PATH
    golden_path: Path = DEFAULT_GOLDEN
    gen_runs_dir: Path = DEFAULT_GEN_RUNS_DIR
    force: bool = False


def build_sample(options: SampleOptions) -> CalibrationSample:
    """Pick the calibration questions.

    Reads the golden set and the generation runs (answers only to hash them), never a
    judgement file. Per type (in `QUOTAS` order) a seeded draw picks the questions;
    the chosen list then takes the runs in turn, so each run gets about a third and
    each type is spread over the runs.
    """
    if not options.runs or len(set(options.runs)) != len(options.runs):
        raise RunError("--runs needs one or more distinct run names")
    golden = load_golden(options.golden_path)
    golden_hash = golden_sha256(options.golden_path)
    by_type: dict[QuestionType, list[str]] = {t: [] for t in QUOTAS}
    for entry in golden:
        by_type[entry.type].append(entry.id)
    answers: dict[str, dict[str, str]] = {}
    for name in options.runs:
        path = options.gen_runs_dir / f"{name}.json"
        if not path.is_file():
            raise RunError(f"generation run not found: {path}")
        run = load_gen_run(path)
        recorded = run.meta.get("retrieval", {}).get("golden_sha256")
        if recorded != golden_hash:
            raise RunError(
                f"run {name!r} was made on golden sha256 {str(recorded)[:12]}, "
                f"but {options.golden_path} is {golden_hash[:12]}"
            )
        answers[name] = {q.id: q.answer for q in run.questions}
    allocation = allocate_by_type(options.size)
    # A seeded draw makes the sample reproducible; it is not used for security.
    rng = random.Random(options.seed)  # nosec B311
    chosen: list[str] = []
    for qtype, count in allocation.items():
        pool = sorted(by_type[qtype])
        if len(pool) < count:
            raise RunError(
                f"golden has {len(pool)} {qtype.value} questions, need {count}"
            )
        chosen.extend(sorted(rng.sample(pool, count)))
    entries: list[SampleEntry] = []
    for position, qid in enumerate(chosen):
        run_name = options.runs[position % len(options.runs)]
        if qid not in answers[run_name]:
            raise RunError(f"run {run_name!r} has no answer for {qid}")
        entries.append(SampleEntry(qid, run_name, _sha256(answers[run_name][qid])))
    meta: dict[str, Any] = {
        "version": SAMPLE_VERSION,
        "note": SAMPLE_NOTE,
        "runs": list(options.runs),
        "seed": options.seed,
        "size": options.size,
        "golden_sha256": golden_hash,
        "allocation": {t.value: n for t, n in allocation.items()},
        "per_run": {n: sum(e.run == n for e in entries) for n in options.runs},
    }
    return CalibrationSample(meta, tuple(sorted(entries, key=lambda e: e.id)))


def sample_to_text(sample: CalibrationSample) -> str:
    body = {
        "meta": sample.meta,
        "entries": [
            {"id": e.id, "run": e.run, "answer_sha256": e.answer_sha256}
            for e in sample.entries
        ],
    }
    return json.dumps(body, indent=2, ensure_ascii=False) + "\n"


def load_sample(path: Path | str) -> CalibrationSample:
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
        meta = dict(data["meta"])
        entries = tuple(
            SampleEntry(str(e["id"]), str(e["run"]), str(e["answer_sha256"]))
            for e in data["entries"]
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise SampleFormatError(f"{source}: {type(exc).__name__}: {exc}") from exc
    ids = [e.id for e in entries]
    if not entries or len(set(ids)) != len(ids):
        raise SampleFormatError(f"{source}: needs distinct question ids, at least one")
    return CalibrationSample(meta, entries)


def sample_command(options: SampleOptions) -> list[str]:
    """Write the sample file; refuses to replace one without `force`."""
    if options.out.exists() and not options.force:
        raise RunError(f"{options.out} exists; pass --force to replace the sample")
    sample = build_sample(options)
    _write_text(options.out, sample_to_text(sample))
    per_run = ", ".join(f"{n} {r}" for r, n in sample.meta["per_run"].items())
    allocation = ", ".join(f"{t} {n}" for t, n in sample.meta["allocation"].items())
    return [
        f"wrote {options.out}: {len(sample.entries)} questions ({per_run})",
        f"by type: {allocation}",
    ]


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Rate sheet and key (blind), and the import of the raw ratings
# ---------------------------------------------------------------------------

SHEET_NAME = "sheet.md"
KEY_NAME = "key.json"
RAW_NAME = "ratings_raw.jsonl"

SHEET_HOW_TO = """\
## How to answer

Rate every item below on the four yes/no questions above. The lines about
`unsupported_claims` and the reason do not apply here: use the `note` field instead.
Write one JSON line per item to a file named `ratings_raw.jsonl`, for example:

```
{"item": 7, "faithful": true, "citations_correct": true, "relevant": true, "says_not_covered": false, "note": "short"}
```

Rules: every item exactly once; the four values are `true` or `false`; the note is one
short phrase (at most 200 characters) and quotes no evidence text.
"""  # noqa: E501 - the example line is one JSON line


def _require_outside_repo(directory: Path) -> Path:
    resolved = directory.resolve()
    if resolved == REPO_ROOT or resolved.is_relative_to(REPO_ROOT):
        raise RunError(
            f"rate-sheet directory {resolved} is inside the repository; the sheet "
            "holds chunk text, which must never be committed. Use a directory "
            "outside it (e.g. a scratchpad)."
        )
    return resolved


def shuffled_order(sample: CalibrationSample) -> list[SampleEntry]:
    """The sample in the (seeded) order the rater sees it."""
    seed = sample.meta.get("seed", DEFAULT_SAMPLE_SEED)
    order = list(sample.entries)
    random.Random(f"rate-sheet:{seed}").shuffle(order)  # nosec B311
    return order


def render_rate_sheet(items: Sequence[JudgeItem]) -> str:
    """The sheet text: the judge rubric, how to answer, then the items in order.

    Each item shows the question, the evidence block and the answer, in the judge
    prompt's wording. Nothing else: no run, model, prompt, type or citation-rule result.
    """
    from app.evaluation.judge import JUDGE_RUBRIC

    parts = ["# Rating sheet\n\n## Rubric\n\n", JUDGE_RUBRIC, "\n\n", SHEET_HOW_TO]
    for number, item in enumerate(items, start=1):
        parts.append(
            f"\n---\n\n## item {number:02d}\n\n"
            f"Question:\n{item.question}\n\n"
            f"Evidence (numbered as the answer's author saw it):\n{item.evidence}\n\n"
            f"Answer to check:\n{item.answer}\n"
        )
    return "".join(parts)


@dataclass(frozen=True)
class RateSheetOptions:
    out_dir: Path
    sample: Path = DEFAULT_SAMPLE_PATH
    golden_path: Path = DEFAULT_GOLDEN
    runs_dir: Path = DEFAULT_RUNS_DIR
    gen_runs_dir: Path = DEFAULT_GEN_RUNS_DIR


async def rate_sheet_command(
    options: RateSheetOptions, services: JudgeServices | None = None
) -> list[str]:
    """Write `sheet.md` and `key.json` into a folder outside the repository."""
    from app.evaluation.judge import (
        JudgeServices as _JudgeServices,
    )
    from app.evaluation.judge import (
        _load_run_and_golden,
        build_judge_items,
    )

    target = _require_outside_repo(options.out_dir)  # before anything is read
    services = services or _JudgeServices(client_factory=_fresh_qdrant_client)
    sample = load_sample(options.sample)
    if sample.meta.get("golden_sha256") != golden_sha256(options.golden_path):
        raise SampleFormatError(
            f"{options.sample} was made on another golden file than "
            f"{options.golden_path}"
        )
    built: dict[tuple[str, str], JudgeItem] = {}
    for run_name in sorted({e.run for e in sample.entries}):
        run, entries = _load_run_and_golden(
            run_name, options.gen_runs_dir, options.golden_path
        )
        wanted = {e.id: e for e in sample.entries if e.run == run_name}
        answers = [q for q in run.questions if q.id in wanted]
        if len(answers) != len(wanted):
            raise SampleFormatError(f"run {run_name!r} lacks sampled answers")
        stale = [
            a.id for a in answers if _sha256(a.answer) != wanted[a.id].answer_sha256
        ]
        if stale:
            raise SampleFormatError(
                f"run {run_name!r}: answer changed since the sample was made: "
                + ", ".join(stale[:8])
            )
        items = await build_judge_items(
            run,
            entries,
            answers,
            services,
            runs_dir=options.runs_dir,
            golden_path=options.golden_path,
        )
        built.update({(run_name, item.id): item for item in items})
    order = shuffled_order(sample)
    sheet = render_rate_sheet([built[(e.run, e.id)] for e in order])
    key = {str(n): {"run": e.run, "id": e.id} for n, e in enumerate(order, start=1)}
    target.mkdir(parents=True, exist_ok=True)
    _write_text(target / SHEET_NAME, sheet)
    _write_text(target / KEY_NAME, json.dumps(key, indent=2) + "\n")
    return [
        f"wrote {target / SHEET_NAME} ({len(order)} items) and {target / KEY_NAME}",
        f"the rater writes one JSON line per item to {target / RAW_NAME}",
        "the sheet holds chunk text: do not commit it",
    ]


def _fresh_qdrant_client() -> Any:
    """A new client each time: `build_judge_items` closes the one it is given, and
    the app's cached client would be unusable for the second run."""
    from qdrant_client import AsyncQdrantClient

    url = os.getenv("QDRANT_URL", "http://localhost:6333")
    return AsyncQdrantClient(url=url)


def _load_key(path: Path) -> dict[int, tuple[str, str]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {int(k): (str(v["run"]), str(v["id"])) for k, v in raw.items()}
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise RatingsImportError(f"{path}: {type(exc).__name__}: {exc}") from exc


def _check_rating_row(number: int, row: Any) -> list[str]:
    """Problems with one raw line (empty when it is fine)."""
    if not isinstance(row, dict):
        return [f"line {number}: not an object"]
    problems: list[str] = []
    extra = sorted(set(row) - {"item", "note", *RATING_CRITERIA})
    if extra:
        problems.append(f"line {number}: unexpected field(s) {', '.join(extra)}")
    bad = [c for c in RATING_CRITERIA if not isinstance(row.get(c), bool)]
    if bad:
        problems.append(f"line {number}: {', '.join(bad)} must be true or false")
    note = row.get("note", "")
    if not isinstance(note, str) or len(note) > NOTE_MAX_CHARS:
        problems.append(
            f"line {number}: note must be text of at most {NOTE_MAX_CHARS} characters"
        )
    return problems


def rate_import_command(
    raw_path: Path,
    key_path: Path,
    out: Path = DEFAULT_RATINGS_PATH,
    *,
    force: bool = False,
) -> list[str]:
    """Check the raw ratings against the key and write the ratings file.

    The output is read by `judge.load_ratings`: a `meta` line, then one line per
    answer with `run`, `id`, the four criteria and a short `note`.
    """
    if out.exists() and not force:
        raise RatingsImportError(f"{out} exists; pass --force to replace it")
    key = _load_key(key_path)
    try:
        text = raw_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RatingsImportError(f"{raw_path}: {exc}") from exc
    rows: dict[int, dict[str, Any]] = {}
    problems: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"line {number}: invalid JSON")
            continue
        item = row.get("item") if isinstance(row, dict) else None
        if isinstance(item, bool) or not isinstance(item, int) or item not in key:
            problems.append(f"line {number}: unknown item {item!r}")
        elif item in rows:
            problems.append(f"line {number}: item {item} rated twice")
        else:
            rows[item] = row
            problems.extend(_check_rating_row(number, row))
    missing = sorted(set(key) - set(rows))
    if missing:
        problems.append("missing item(s): " + ", ".join(str(i) for i in missing))
    if problems:
        shown = "; ".join(problems[:10]) + (" ..." if len(problems) > 10 else "")
        raise RatingsImportError(f"{raw_path}: {len(problems)} problem(s): {shown}")
    meta = {"meta": {"rater": "claude", "n": len(rows), "note": RATER_NOTE}}
    lines = [json.dumps(meta, ensure_ascii=False)]
    for item in sorted(rows, key=lambda i: (key[i][1], key[i][0])):
        run, qid = key[item]
        record: dict[str, Any] = {"run": run, "id": qid}
        record.update({c: rows[item][c] for c in RATING_CRITERIA})
        record["note"] = rows[item].get("note", "")
        lines.append(json.dumps(record, ensure_ascii=False))
    _write_text(out, "\n".join(lines) + "\n")
    return [f"wrote {out}: {len(rows)} ratings"]


__all__ = [
    "CalibrationSample",
    "KappaResult",
    "RatingsImportError",
    "RepeatResult",
    "SampleEntry",
    "SampleFormatError",
    "SampleOptions",
    "allocate_by_type",
    "build_sample",
    "cohen_kappa",
    "load_sample",
    "rate_import_command",
    "rate_sheet_command",
    "render_rate_sheet",
    "repeat_agreement",
    "sample_command",
]
