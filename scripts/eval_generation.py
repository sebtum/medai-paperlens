"""Generation evaluation CLI (Phase 11).

Run as a module:  python -m scripts.eval_generation {generate}

Only argument parsing, `.env` loading (like scripts/eval_retrieval.py) and printing
live here. The logic is in `app/evaluation/generation.py`. Later tasks add more
subcommands (judge, compare, ...): write a `_add_<name>(sub)` function, call it from
`build_parser`, and add a branch to `_dispatch`. Exit code 1 on any failure; the full
message goes to the log.
"""

import argparse
import asyncio
import logging
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import dotenv

from app.evaluation.generation import (
    DEFAULT_GEN_RUNS_DIR,
    DEFAULT_RETRIEVAL_RUN,
    DEFAULT_TOP_K,
    PROMPTS,
    GenerateOptions,
    GenerationServices,
    GenRunFormatError,
    generate_command,
)
from app.evaluation.runner import (
    DEFAULT_GOLDEN,
    DEFAULT_RUNS_DIR,
    EVAL_ERRORS,
)
from app.workflow.generate import DEFAULT_EVIDENCE_BUDGET_TOKENS

logger = logging.getLogger(__name__)

CLI_ERRORS: tuple[type[Exception], ...] = (*EVAL_ERRORS, GenRunFormatError)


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
        choices=sorted(PROMPTS),
        help="Prompt version from the registry.",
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
        "--force", action="store_true", help="Overwrite an existing run file."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.eval_generation",
        description="Generation evaluation runner (Phase 11).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_generate(sub)
    return parser


def _question_ids(value: str | None) -> tuple[str, ...]:
    return tuple(part.strip() for part in (value or "").split(",") if part.strip())


def _dispatch(args: argparse.Namespace, services: GenerationServices) -> list[str]:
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
        )
        return asyncio.run(generate_command(options, services))
    raise AssertionError(f"unhandled command {args.command!r}")


def main(
    argv: Sequence[str] | None = None,
    *,
    services: GenerationServices | None = None,
    load_env: Callable[[], object] = dotenv.load_dotenv,
) -> int:
    """CLI entry point; returns the process exit code. Collaborators are injectable."""
    args = build_parser().parse_args(argv)
    load_env()  # `.env` is read like the API and the other scripts do
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    try:
        lines = _dispatch(args, services or GenerationServices())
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
