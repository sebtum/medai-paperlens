"""Safety classifier evaluation CLI (Phase 11, T3).

Run as a module:  python -m scripts.eval_safety {run,validate}

    run --classifier phrases   measure one registered classifier on the safety set
                               and the golden questions; writes
                               safety_runs/<name>.json and reports/safety-<name>.md
    validate                   check the safety file (ids, labels, kinds, split
                               balance, duplicates against the golden set)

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
    CLASSIFIERS,
    DEFAULT_GOLDEN,
    DEFAULT_REPORTS_DIR,
    DEFAULT_SAFETY,
    DEFAULT_SAFETY_RUNS_DIR,
    SafetyFormatError,
    classifier_names,
    load_safety,
    run_classifier,
    save_safety_run,
    split_metrics,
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


def main(
    argv: Sequence[str] | None = None,
    *,
    load_env: Callable[[], object] = dotenv.load_dotenv,
) -> int:
    """CLI entry point; returns the process exit code."""
    args = build_parser().parse_args(argv)
    load_env()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    try:
        lines = _validate(args) if args.command == "validate" else _run(args)
    except (SafetyFormatError, GoldenFormatError, OSError) as exc:
        logger.error("%s", exc)
        return 1
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
