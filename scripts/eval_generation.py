"""Generation evaluation CLI (Phase 11).

Run as a module:  python -m scripts.eval_generation COMMAND
with COMMAND one of generate, judge, compare, agreement, stability, sample,
rate-sheet, rate-import, support, upload.

Only argument parsing, `.env` loading (like scripts/eval_retrieval.py), the real
LangSmith factories and printing live here. The logic is in
`app/evaluation/generation.py` (generate), `app/evaluation/judge.py` (judge, compare,
agreement, stability), `app/evaluation/agreement.py` (sample, rate-sheet,
rate-import), `app/evaluation/support_eval.py` (support) and
`app/evaluation/langsmith_eval.py` (upload: opt-in, needs LANGSMITH_API_KEY, syncs the
golden set first). To add a subcommand: write a
`_add_<name>(sub)` function, call it from `build_parser`, and add a branch to
`_dispatch`. Exit code 1 on any failure; the full message goes to the log.
"""

import argparse
import asyncio
import logging
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import dotenv

from app.evaluation.agreement import (
    DEFAULT_RATINGS_PATH,
    DEFAULT_SAMPLE_PATH,
    DEFAULT_SAMPLE_RUNS,
    DEFAULT_SAMPLE_SEED,
    DEFAULT_SAMPLE_SIZE,
    RateSheetOptions,
    SampleOptions,
    rate_import_command,
    rate_sheet_command,
    sample_command,
)
from app.evaluation.gen_report import (
    render_agreement,
    render_gen_comparison,
    render_stability,
)
from app.evaluation.generation import (
    DEFAULT_GEN_RUNS_DIR,
    DEFAULT_RETRIEVAL_RUN,
    DEFAULT_TOP_K,
    PROMPT_CHOICES,
    GenerateOptions,
    GenerationServices,
    GenRunFormatError,
    generate_command,
)
from app.evaluation.judge import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGEMENTS_DIR,
    SPACING_SECONDS,
    STABILITY_SAMPLE,
    STABILITY_SEED,
    JudgementsFormatError,
    JudgeOptions,
    JudgeServices,
    StabilityOptions,
    agreement_command,
    compare_command,
    judge_command,
    stability_command,
)
from app.evaluation.langsmith_eval import (
    AevaluateFn,
    UploadClient,
    UploadErrorCallback,
    UploadOptions,
    UploadServices,
    upload_command,
)
from app.evaluation.langsmith_sync import DATASET_NAME, SyncError
from app.evaluation.runner import (
    DEFAULT_GOLDEN,
    DEFAULT_PAPERS_DIR,
    DEFAULT_RUNS_DIR,
    EVAL_ERRORS,
)
from app.evaluation.support_eval import (
    DEFAULT_RATINGS_PATHS,
    SupportOptions,
    SupportServices,
    render_support,
    support_command,
)
from app.workflow.generate import DEFAULT_EVIDENCE_BUDGET_TOKENS
from app.workflow.grounding import SupportCheckError
from scripts.sync_golden import run_git

logger = logging.getLogger(__name__)

CLI_ERRORS: tuple[type[Exception], ...] = (
    *EVAL_ERRORS,
    GenRunFormatError,
    JudgementsFormatError,
    SupportCheckError,
    SyncError,
)


def _add_generate(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    generate = sub.add_parser(
        "generate",
        help="Answer the golden questions on stored retrieval and write a run.",
    )
    generate.add_argument("--name", required=True, help="Run name (the file stem).")
    generate.add_argument(
        "--generator",
        required=True,
        metavar="PROVIDER:MODEL",
        help="For example ollama:qwen3:0.6b or gemini:gemini-3.5-flash-lite.",
    )
    generate.add_argument(
        "--prompt",
        required=True,
        choices=PROMPT_CHOICES,
        help="Prompt version from the registry, or occ (the OCC-RAG layout).",
    )
    generate.add_argument(
        "--retrieval-run",
        default=DEFAULT_RETRIEVAL_RUN,
        help="Retrieval run whose stored hits are the evidence (default: %(default)s).",
    )
    generate.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Stored hits per question given to the generator (default: %(default)s).",
    )
    generate.add_argument(
        "--questions",
        help="Comma-separated question ids (for example q001,q011); default: all.",
    )
    generate.add_argument(
        "--budget-tokens",
        type=int,
        default=DEFAULT_EVIDENCE_BUDGET_TOKENS,
        help="Evidence budget of the prompt builder (default: %(default)s).",
    )
    generate.add_argument(
        "--golden",
        default=str(DEFAULT_GOLDEN),
        help="Golden JSONL file (default: %(default)s).",
    )
    generate.add_argument(
        "--runs-dir",
        default=str(DEFAULT_RUNS_DIR),
        help="Directory of retrieval run files (default: %(default)s).",
    )
    generate.add_argument(
        "--out-dir",
        default=str(DEFAULT_GEN_RUNS_DIR),
        help="Directory for the generation run file (default: %(default)s).",
    )
    generate.add_argument(
        "--dump-reasoning",
        metavar="DIR",
        help="With --prompt occ: write the model's reasoning to this folder, which "
        "must be outside the repository (the reasoning quotes paper text).",
    )
    generate.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing run file and discard a partial one (start over). "
        "Without it, the same command resumes an unfinished run.",
    )


def _add_judge_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help="Gemini model that judges (default: %(default)s).",
    )
    parser.add_argument(
        "--golden",
        default=str(DEFAULT_GOLDEN),
        help="Golden JSONL file (default: %(default)s).",
    )
    parser.add_argument(
        "--gen-runs-dir",
        default=str(DEFAULT_GEN_RUNS_DIR),
        help="Directory of generation run files (default: %(default)s).",
    )
    parser.add_argument(
        "--judgements-dir",
        default=str(DEFAULT_JUDGEMENTS_DIR),
        help="Directory of judgement files (default: %(default)s).",
    )


def _add_out(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", help="Also write the report to this markdown file.")


def _add_judge(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    judge = sub.add_parser(
        "judge",
        help="Judge the answers of a run (resumes; rate limit 15 calls a minute).",
    )
    judge.add_argument("--run", required=True, help="Generation run name.")
    judge.add_argument(
        "--questions", help="Comma-separated question ids to judge; default: all."
    )
    judge.add_argument(
        "--runs-dir",
        default=str(DEFAULT_RUNS_DIR),
        help="Directory of retrieval run files (default: %(default)s).",
    )
    judge.add_argument(
        "--spacing-seconds",
        type=float,
        default=SPACING_SECONDS,
        help="Minimum seconds between judge calls (default: %(default)s).",
    )
    _add_judge_paths(judge)


def _add_compare(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    compare = sub.add_parser(
        "compare", help="Compare two judged runs on 'answer passes' (B against A)."
    )
    compare.add_argument("run_a", help="Baseline run name.")
    compare.add_argument("run_b", help="Candidate run name.")
    _add_judge_paths(compare)
    _add_out(compare)


def _add_agreement(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    agreement = sub.add_parser(
        "agreement",
        help="Cohen's kappa between Claude's ratings and the judge, per criterion.",
    )
    agreement.add_argument(
        "--ratings", required=True, help="Ratings JSONL (run, id, four criteria)."
    )
    agreement.add_argument(
        "--judgements",
        required=True,
        nargs="+",
        help="One or more judgement files (data/eval/judgements/*.jsonl).",
    )
    agreement.add_argument(
        "--golden",
        default=str(DEFAULT_GOLDEN),
        help="Golden JSONL file (default: %(default)s).",
    )
    _add_out(agreement)


def _add_stability(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    stability = sub.add_parser(
        "stability",
        help="Judge a seeded sample of a judged run again and compare the verdicts.",
    )
    stability.add_argument("--run", required=True, help="Generation run name.")
    stability.add_argument(
        "--sample",
        type=int,
        default=STABILITY_SAMPLE,
        help="Number of answers to judge again (default: %(default)s).",
    )
    stability.add_argument(
        "--seed",
        type=int,
        default=STABILITY_SEED,
        help="Seed of the sample (default: %(default)s).",
    )
    stability.add_argument(
        "--runs-dir",
        default=str(DEFAULT_RUNS_DIR),
        help="Directory of retrieval run files (default: %(default)s).",
    )
    stability.add_argument(
        "--spacing-seconds",
        type=float,
        default=SPACING_SECONDS,
        help="Minimum seconds between judge calls (default: %(default)s).",
    )
    _add_judge_paths(stability)
    _add_out(stability)


def _add_sample(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sample = sub.add_parser(
        "sample",
        help="Pick the calibration answers (ids and hashes only; reads no judgement).",
    )
    sample.add_argument(
        "--runs",
        nargs="+",
        default=list(DEFAULT_SAMPLE_RUNS),
        help="Generation runs taken in turn (default: %(default)s).",
    )
    sample.add_argument(
        "--size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Questions (default: %(default)s).",
    )
    sample.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SAMPLE_SEED,
        help="Seed (default: %(default)s).",
    )
    sample.add_argument(
        "--out",
        default=str(DEFAULT_SAMPLE_PATH),
        help="Sample file (default: %(default)s).",
    )
    sample.add_argument(
        "--golden",
        default=str(DEFAULT_GOLDEN),
        help="Golden JSONL (default: %(default)s).",
    )
    sample.add_argument(
        "--gen-runs-dir",
        default=str(DEFAULT_GEN_RUNS_DIR),
        help="Directory of generation run files (default: %(default)s).",
    )
    sample.add_argument(
        "--force", action="store_true", help="Replace an existing sample file."
    )


def _add_rate_sheet(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sheet = sub.add_parser(
        "rate-sheet",
        help="Write the blind rating sheet and key to a folder outside the repo.",
    )
    sheet.add_argument(
        "--sample",
        default=str(DEFAULT_SAMPLE_PATH),
        help="Sample (default: %(default)s).",
    )
    sheet.add_argument(
        "--out-dir", required=True, help="Folder outside the repo (holds chunk text)."
    )
    sheet.add_argument(
        "--golden",
        default=str(DEFAULT_GOLDEN),
        help="Golden JSONL (default: %(default)s).",
    )
    sheet.add_argument(
        "--runs-dir",
        default=str(DEFAULT_RUNS_DIR),
        help="Directory of retrieval run files (default: %(default)s).",
    )
    sheet.add_argument(
        "--gen-runs-dir",
        default=str(DEFAULT_GEN_RUNS_DIR),
        help="Directory of generation run files (default: %(default)s).",
    )


def _add_rate_import(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    rate_import = sub.add_parser(
        "rate-import",
        help="Check the raw blind ratings and write the ratings file.",
    )
    rate_import.add_argument("--raw", required=True, help="ratings_raw.jsonl.")
    rate_import.add_argument("--key", required=True, help="key.json of the rate sheet.")
    rate_import.add_argument(
        "--out",
        default=str(DEFAULT_RATINGS_PATH),
        help="Ratings file (default: %(default)s).",
    )
    rate_import.add_argument(
        "--force", action="store_true", help="Replace an existing ratings file."
    )


def _add_support(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    support = sub.add_parser(
        "support",
        help="Measure the NLI support check against the judge and Claude's ratings.",
    )
    support.add_argument(
        "--run",
        required=True,
        action="append",
        help="Judged generation run name; repeat for several runs in one report.",
    )
    support.add_argument(
        "--questions",
        help="Comma-separated question ids (a timing trial); default: all.",
    )
    support.add_argument(
        "--ratings",
        nargs="+",
        default=[str(p) for p in DEFAULT_RATINGS_PATHS],
        help="Claude's ratings files (default: %(default)s).",
    )
    support.add_argument(
        "--note",
        default="",
        help="Text about the conditions of the run, copied into the report.",
    )
    _add_judge_paths(support)
    _add_out(support)


def _add_upload(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    upload = sub.add_parser(
        "upload",
        help="Sync the golden set and upload a judged run to LangSmith (opt-in, needs "
        "LANGSMITH_API_KEY; stored answers and verdicts only).",
    )
    upload.add_argument("--run", required=True, help="Judged generation run name.")
    upload.add_argument(
        "--papers-dir",
        default=os.getenv("PAPERS_DIR", str(DEFAULT_PAPERS_DIR)),
        help="Paper manifests used to validate the golden set (env: PAPERS_DIR).",
    )
    upload.add_argument(
        "--dataset",
        default=DATASET_NAME,
        help="LangSmith dataset name (default: %(default)s).",
    )
    _add_judge_paths(upload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.eval_generation",
        description="Generation evaluation runner (Phase 11).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_generate(sub)
    _add_judge(sub)
    _add_compare(sub)
    _add_agreement(sub)
    _add_stability(sub)
    _add_sample(sub)
    _add_rate_sheet(sub)
    _add_rate_import(sub)
    _add_support(sub)
    _add_upload(sub)
    return parser


def _question_ids(value: str | None) -> tuple[str, ...]:
    return tuple(part.strip() for part in (value or "").split(",") if part.strip())


def _report_lines(text: str, out: str | None) -> list[str]:
    """The report as printed lines; also written to `--out` when given."""
    if out:
        target = Path(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
    return text.rstrip("\n").splitlines()


def _judge_services(
    args: argparse.Namespace, base: JudgeServices | None
) -> JudgeServices:
    services = base or JudgeServices()
    services.spacing_s = args.spacing_seconds
    return services


def _langsmith_client(on_upload_error: UploadErrorCallback) -> UploadClient:
    from langsmith import Client

    # `Client` has narrower signatures than the protocol (as in scripts.sync_golden,
    # which types it `Any`); the method names are checked by the tests.
    return cast(UploadClient, Client(tracing_error_callback=on_upload_error))


def _langsmith_aevaluate() -> AevaluateFn:
    from langsmith import aevaluate

    return aevaluate


def _upload_services() -> UploadServices:
    """The real LangSmith collaborators of `upload`; nothing is created until used."""
    return UploadServices(
        client_factory=_langsmith_client,
        aevaluate_factory=_langsmith_aevaluate,
        git=run_git,
    )


def _dispatch(
    args: argparse.Namespace,
    services: GenerationServices,
    judge_services: JudgeServices | None = None,
    support_services: SupportServices | None = None,
    upload_services: UploadServices | None = None,
) -> list[str]:
    """Run the chosen command; returns the lines to print."""
    if args.command == "generate":
        options = GenerateOptions(
            name=args.name,
            generator=args.generator,
            prompt=args.prompt,
            retrieval_run=args.retrieval_run,
            top_k=args.top_k,
            questions=_question_ids(args.questions),
            golden_path=Path(args.golden),
            runs_dir=Path(args.runs_dir),
            out_dir=Path(args.out_dir),
            budget_tokens=args.budget_tokens,
            force=args.force,
            dump_reasoning=Path(args.dump_reasoning) if args.dump_reasoning else None,
        )
        return asyncio.run(generate_command(options, services))
    if args.command == "judge":
        return asyncio.run(
            judge_command(
                JudgeOptions(
                    run=args.run,
                    judge_model=args.judge_model,
                    questions=_question_ids(args.questions),
                    golden_path=Path(args.golden),
                    runs_dir=Path(args.runs_dir),
                    gen_runs_dir=Path(args.gen_runs_dir),
                    judgements_dir=Path(args.judgements_dir),
                ),
                _judge_services(args, judge_services),
            )
        )
    if args.command == "compare":
        comparison = asyncio.run(
            compare_command(
                args.run_a,
                args.run_b,
                judge_model=args.judge_model,
                golden_path=Path(args.golden),
                gen_runs_dir=Path(args.gen_runs_dir),
                judgements_dir=Path(args.judgements_dir),
            )
        )
        return _report_lines(render_gen_comparison(comparison), args.out)
    if args.command == "agreement":
        agreement = agreement_command(
            Path(args.ratings),
            [Path(p) for p in args.judgements],
            golden_path=Path(args.golden),
        )
        return _report_lines(render_agreement(agreement), args.out)
    if args.command == "stability":
        stability = asyncio.run(
            stability_command(
                StabilityOptions(
                    run=args.run,
                    sample=args.sample,
                    seed=args.seed,
                    judge_model=args.judge_model,
                    golden_path=Path(args.golden),
                    runs_dir=Path(args.runs_dir),
                    gen_runs_dir=Path(args.gen_runs_dir),
                    judgements_dir=Path(args.judgements_dir),
                ),
                _judge_services(args, judge_services),
            )
        )
        return _report_lines(render_stability(stability), args.out)
    if args.command == "sample":
        return sample_command(
            SampleOptions(
                runs=tuple(args.runs),
                size=args.size,
                seed=args.seed,
                out=Path(args.out),
                golden_path=Path(args.golden),
                gen_runs_dir=Path(args.gen_runs_dir),
                force=args.force,
            )
        )
    if args.command == "rate-sheet":
        return asyncio.run(
            rate_sheet_command(
                RateSheetOptions(
                    out_dir=Path(args.out_dir),
                    sample=Path(args.sample),
                    golden_path=Path(args.golden),
                    runs_dir=Path(args.runs_dir),
                    gen_runs_dir=Path(args.gen_runs_dir),
                ),
                judge_services,
            )
        )
    if args.command == "rate-import":
        return rate_import_command(
            Path(args.raw), Path(args.key), Path(args.out), force=args.force
        )
    if args.command == "support":
        support = asyncio.run(
            support_command(
                SupportOptions(
                    runs=tuple(args.run),
                    questions=_question_ids(args.questions),
                    golden_path=Path(args.golden),
                    gen_runs_dir=Path(args.gen_runs_dir),
                    judgements_dir=Path(args.judgements_dir),
                    judge_model=args.judge_model,
                    ratings_paths=tuple(Path(p) for p in args.ratings),
                    note=args.note,
                ),
                support_services or SupportServices(),
            )
        )
        return _report_lines(render_support(support), args.out)
    if args.command == "upload":
        return asyncio.run(
            upload_command(
                UploadOptions(
                    run=args.run,
                    judge_model=args.judge_model,
                    golden_path=Path(args.golden),
                    papers_dir=Path(args.papers_dir),
                    gen_runs_dir=Path(args.gen_runs_dir),
                    judgements_dir=Path(args.judgements_dir),
                    dataset_name=args.dataset,
                ),
                upload_services or _upload_services(),
            )
        )
    raise AssertionError(f"unhandled command {args.command!r}")


def main(
    argv: Sequence[str] | None = None,
    *,
    services: GenerationServices | None = None,
    judge_services: JudgeServices | None = None,
    support_services: SupportServices | None = None,
    upload_services: UploadServices | None = None,
    load_env: Callable[[], object] = dotenv.load_dotenv,
) -> int:
    """CLI entry point; returns the process exit code. Collaborators are injectable."""
    args = build_parser().parse_args(argv)
    load_env()  # `.env` is read like the API and the other scripts do
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    try:
        lines = _dispatch(
            args,
            services or GenerationServices(),
            judge_services,
            support_services,
            upload_services,
        )
    except CLI_ERRORS as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:  # Qdrant/Ollama/Gemini/network errors
        logger.error("%s failed: %s: %s", args.command, type(exc).__name__, exc)
        return 1
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
