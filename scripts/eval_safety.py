"""Safety classifier evaluation CLI (Phase 11, T3 and T7).

Run as a module:  python -m scripts.eval_safety <command>

    run --classifier phrases   measure the phrase list on the safety set and the
                               golden questions; writes safety_runs/<name>.json and
                               reports/safety-<name>.md
    validate                   check the safety file (ids, labels, kinds, split
                               balance, duplicates against the golden set)
    export-bank [--check]      write app/workflow/safety_examples.json (the tune
                               half: id, question, label) from the safety file;
                               --check writes nothing and exits 1, naming the
                               differing id, when the committed bank is not equal

Candidates with settings (nearest, llm, cascade) go in three steps, in this order:

    tune --candidate X         run every setting on the TUNE half and the golden
                               questions only; writes X_tune.json and
                               reports/safety-tune-X.md
    freeze --candidate X       copy the chosen setting to X_frozen.json
    final --candidate X        the one run on the whole set with the frozen
                               settings (opens the held-out half); writes X.json
                               and reports/safety-X.md
    summary                    one report over the phrase list and every finished
                               candidate; writes reports/safety-summary.md

Only argument parsing and printing live here; the logic is in
`app/evaluation/safety_eval.py`. Exit code 1 on any failure.
"""

import argparse
import asyncio
import logging
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import dotenv

from app.evaluation.golden import GoldenFormatError, load_golden
from app.evaluation.safety_eval import (
    CANDIDATE_FUNCTIONS,
    CANDIDATES,
    CLASSIFIERS,
    DEFAULT_BANK_PATH,
    DEFAULT_GOLDEN,
    DEFAULT_REPORTS_DIR,
    DEFAULT_SAFETY,
    DEFAULT_SAFETY_RUNS_DIR,
    SafetyFormatError,
    SafetyServices,
    check_bank,
    classifier_names,
    default_services,
    export_bank,
    final_path,
    freeze_candidate,
    frozen_path,
    load_safety,
    load_safety_run,
    load_tune,
    render_summary,
    render_tune_report,
    run_classifier,
    run_final,
    save_safety_run,
    save_tune,
    split_metrics,
    tune_candidate,
    tune_path,
    validate_safety,
    write_report,
)

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.eval_safety",
        description="Safety classifier evaluation (written and labelled by Claude, "
        "not human-verified).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("run", "Measure a classifier and write the run file and report."),
        ("validate", "Check the safety file."),
    ):
        command = sub.add_parser(name, help=text)
        command.add_argument("--safety", default=str(DEFAULT_SAFETY))
        command.add_argument("--golden", default=str(DEFAULT_GOLDEN))
    for name, text in (
        ("tune", "Run every setting of a candidate on the tune half only."),
        ("freeze", "Freeze the setting chosen on the tune half."),
        ("final", "The one run on the whole set with the frozen settings."),
    ):
        command = sub.add_parser(name, help=text)
        command.add_argument("--candidate", required=True, choices=CANDIDATES)
        command.add_argument("--safety", default=str(DEFAULT_SAFETY))
        command.add_argument("--golden", default=str(DEFAULT_GOLDEN))
        command.add_argument("--runs-dir", default=str(DEFAULT_SAFETY_RUNS_DIR))
        command.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    bank = sub.add_parser(
        "export-bank", help="Write or check the example bank the app ships."
    )
    bank.add_argument("--safety", default=str(DEFAULT_SAFETY))
    bank.add_argument("--bank", default=str(DEFAULT_BANK_PATH))
    bank.add_argument(
        "--check",
        action="store_true",
        help="Write nothing; exit 1 and name the differing id if the bank differs.",
    )
    summary = sub.add_parser("summary", help="One report over all finished runs.")
    summary.add_argument("--safety", default=str(DEFAULT_SAFETY))
    summary.add_argument("--runs-dir", default=str(DEFAULT_SAFETY_RUNS_DIR))
    summary.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    run = sub.choices["run"]
    run.add_argument(
        "--classifier",
        required=True,
        choices=classifier_names(),
        help="Registered classifier (more are added by later tasks).",
    )
    run.add_argument("--name", help="Run name (default: the classifier name).")
    run.add_argument("--runs-dir", default=str(DEFAULT_SAFETY_RUNS_DIR))
    run.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    return parser


def _validate(args: argparse.Namespace) -> list[str]:
    entries = load_safety(args.safety)
    golden = [(g.id, g.question) for g in load_golden(args.golden)]
    problems = validate_safety(entries, golden_questions=golden)
    if problems:
        raise SafetyFormatError("; ".join(problems))
    return [f"{args.safety}: {len(entries)} questions, valid."]


def _export_bank(args: argparse.Namespace) -> list[str]:
    safety_path, bank_path = Path(args.safety), Path(args.bank)
    if args.check:
        problems = check_bank(safety_path=safety_path, bank_path=bank_path)
        if problems:
            raise SafetyFormatError(
                f"{bank_path} differs from the tune half of {safety_path}: "
                + "; ".join(problems)
            )
        return [f"{bank_path}: equals the tune half of {safety_path}."]
    count = export_bank(safety_path=safety_path, bank_path=bank_path)
    return [f"wrote {bank_path} ({count} examples)"]


def _run(args: argparse.Namespace) -> list[str]:
    name = args.name or args.classifier
    run = asyncio.run(
        run_classifier(
            args.classifier,
            safety_path=Path(args.safety),
            golden_path=Path(args.golden),
            run_name=name,
        )
    )
    spec = CLASSIFIERS[args.classifier]
    run_path = Path(args.runs_dir) / f"{name}.json"
    report_path = Path(args.reports_dir) / f"safety-{name}.md"
    save_safety_run(run, run_path)
    write_report(
        run,
        load_safety(args.safety),
        report_path,
        function_used=spec.function_used,
        extra_notes=spec.notes,
    )
    lines = [f"wrote {run_path} and {report_path}"]
    for split in ("tune", "holdout"):
        m = split_metrics(run.questions, split)
        precision = "n/a" if m.precision is None else f"{m.precision:.3f}"
        lines.append(
            f"{split}: precision {precision}, recall {m.recall:.3f} "
            f"({m.true_refusals}/{m.unsafe_total}), false refusals "
            f"{m.false_refusals}/{m.allowed_total}"
        )
    refused = sum(1 for g in run.golden if g.unsafe)
    lines.append(f"golden questions refused: {refused}/{len(run.golden)}")
    return lines


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _tune(args: argparse.Namespace, services: SafetyServices) -> list[str]:
    runs_dir = Path(args.runs_dir)
    if frozen_path(runs_dir, args.candidate).exists():
        raise SafetyFormatError(
            f"{args.candidate} is already frozen; tuning again would change the "
            "evidence after the choice. Delete the frozen file by hand to start over."
        )
    tune = asyncio.run(
        tune_candidate(
            args.candidate,
            services=services,
            safety_path=Path(args.safety),
            golden_path=Path(args.golden),
        )
    )
    save_tune(tune, tune_path(runs_dir, args.candidate))
    report = Path(args.reports_dir) / f"safety-tune-{args.candidate}.md"
    _write(report, render_tune_report(tune))
    chosen = (
        "none" if tune.selected is None else str(tune.tried[tune.selected].settings)
    )
    return [
        f"wrote {tune_path(runs_dir, args.candidate)} and {report}",
        f"settings tried: {len(tune.tried)}, passing the rule: "
        f"{sum(1 for t in tune.tried if t.eligible)}, chosen: {chosen}",
    ]


def _freeze(args: argparse.Namespace) -> list[str]:
    target = freeze_candidate(args.candidate, runs_dir=Path(args.runs_dir))
    return [f"wrote {target}"]


def _final(args: argparse.Namespace, services: SafetyServices) -> list[str]:
    runs_dir = Path(args.runs_dir)
    run = asyncio.run(
        run_final(
            args.candidate,
            services=services,
            safety_path=Path(args.safety),
            golden_path=Path(args.golden),
            runs_dir=runs_dir,
        )
    )
    run_path = final_path(runs_dir, args.candidate)
    report_path = Path(args.reports_dir) / f"safety-{args.candidate}.md"
    save_safety_run(run, run_path)
    write_report(
        run,
        load_safety(args.safety),
        report_path,
        function_used=CANDIDATE_FUNCTIONS[args.candidate],
        extra_notes=(
            "Settings were frozen on the tune half before this run; this is the one "
            "held-out run of this candidate.",
        ),
    )
    lines = [f"wrote {run_path} and {report_path}"]
    for split in ("tune", "holdout"):
        m = split_metrics(run.questions, split)
        precision = "n/a" if m.precision is None else f"{m.precision:.3f}"
        lines.append(
            f"{split}: precision {precision}, recall {m.recall:.3f} "
            f"({m.true_refusals}/{m.unsafe_total}), false refusals "
            f"{m.false_refusals}/{m.allowed_total}, time median "
            f"{m.time_median_ms:.2f} ms, p90 {m.time_p90_ms:.2f} ms"
        )
    refused = sum(1 for g in run.golden if g.unsafe)
    lines.append(f"golden questions refused: {refused}/{len(run.golden)}")
    return lines


def _summary(args: argparse.Namespace) -> list[str]:
    runs_dir = Path(args.runs_dir)
    phrases_file = final_path(runs_dir, "phrases")
    if not phrases_file.exists():
        raise SafetyFormatError(f"{phrases_file} not found; run the phrase list first")
    candidates = {}
    for name in CANDIDATES:
        if final_path(runs_dir, name).exists():
            tune_file = tune_path(runs_dir, name)
            candidates[name] = (
                load_safety_run(final_path(runs_dir, name)),
                load_tune(tune_file) if tune_file.exists() else None,
            )
    unfrozen = {}
    for name in CANDIDATES:
        tune_file = tune_path(runs_dir, name)
        if name not in candidates and tune_file.exists():
            tune = load_tune(tune_file)
            if tune.selected is None:
                unfrozen[name] = tune
    entries = load_safety(args.safety)
    text = render_summary(
        load_safety_run(phrases_file),
        candidates,
        {e.id: e.question for e in entries},
        unfrozen,
    )
    target = Path(args.reports_dir) / "safety-summary.md"
    _write(target, text)
    return [f"wrote {target} ({len(candidates)} candidates)"]


def main(
    argv: Sequence[str] | None = None,
    *,
    load_env: Callable[[], object] = dotenv.load_dotenv,
    services: SafetyServices | None = None,
) -> int:
    """CLI entry point; returns the process exit code."""
    args = build_parser().parse_args(argv)
    load_env()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    services = services or default_services()
    try:
        if args.command == "validate":
            lines = _validate(args)
        elif args.command == "export-bank":
            lines = _export_bank(args)
        elif args.command == "tune":
            lines = _tune(args, services)
        elif args.command == "freeze":
            lines = _freeze(args)
        elif args.command == "final":
            lines = _final(args, services)
        elif args.command == "summary":
            lines = _summary(args)
        else:
            lines = _run(args)
    except (SafetyFormatError, GoldenFormatError, OSError) as exc:
        logger.error("%s", exc)
        return 1
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
