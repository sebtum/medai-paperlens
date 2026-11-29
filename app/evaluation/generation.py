"""Generation runner: fixed retrieval in, answers and their times out (Phase 11, T4).

A *generation run* takes the stored hits of a retrieval run (the Phase 10 run
`rerank_minilm`, top 5), one generator (`provider:model`) and one prompt version, and
asks the generator to answer every golden question. Only the generator and the prompt
change between runs; retrieval is fixed.

- The prompt comes from the registry `PROMPTS`. `v1` is a frozen copy of the prompt the
  app used when Phase 11 began; the app's own constant may change later, `v1` may not
  (a test pins its sha256). `v2` (T8) is the prompt the app uses now, also pinned.
- The prompt text is built by `build_generation_prompt`, the same function the app's
  `generate_node` calls, so the evidence block is exactly what the app would send.
- Evidence payloads (title, section, page, text) are read from Qdrant at run time and
  stay in memory. The run file stores only `(paper_id, chunk_index)` per evidence item,
  after the budget guard dropped what did not fit. It holds no paper text.
- The answers are our own generated text and are committed with the run.
- Every finished answer is saved at once to `<name>.partial.json` (gitignored), through
  a temporary file. A generation error or an empty answer stops the run, naming the
  question id; a failed or interrupted run leaves only that partial file.
- Running the same command again resumes: only the missing questions are generated.
  A partial file written with other settings is refused; `--force` discards it.
- `<name>.json` is written once, when every question is answered, and the partial file
  is removed. A partial file is not a run: `load_gen_run` refuses it, so it is never
  judged or compared.

Every run record says it is only as good as the golden set, which is LLM-labelled
(Claude), not human-verified.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from qdrant_client import AsyncQdrantClient

from app.evaluation.compare import RunRecord
from app.evaluation.golden import GoldenEntry, QuestionType, golden_sha256, load_golden
from app.evaluation.runner import (
    DEFAULT_GOLDEN,
    DEFAULT_RUNS_DIR,
    EVAL_DIR,
    REPO_ROOT,
    GitRunner,
    RunError,
    git_version,
    load_runs,
)
from app.evaluation.target import ChunkPayload, fetch_chunk_payloads
from app.llm.gemini import GeminiClient
from app.llm.ollama import DEFAULT_NUM_CTX, OllamaClient
from app.models.query import Citation
from app.workflow.generate import (
    DEFAULT_EVIDENCE_BUDGET_TOKENS,
    build_generation_prompt,
)
from app.workflow.grounding import CitationCheck, check_citations
from app.workflow.occ_format import (
    OCC_NUM_PREDICT,
    OCC_PROMPT_TEMPLATE,
    OCC_REFERENCE_RULE_VERSION,
    OCC_SOURCE_TEMPLATE,
    OCC_WARMUP_PROMPT,
    OccAnswer,
    build_occ_prompt,
    parse_occ_output,
)

logger = logging.getLogger(__name__)

DEFAULT_GEN_RUNS_DIR = EVAL_DIR / "gen_runs"
DEFAULT_RETRIEVAL_RUN = "rerank_minilm"
DEFAULT_TOP_K = 5
GENERATION_SEED = 0
"""Sent to Ollama as an option. Not `temperature: 0`: the app uses the model's own
sampling defaults, and greedy decoding makes small Qwen3 models repeat themselves."""

THINKING_MODEL_PREFIXES = ("qwen3",)
"""Models with a thinking mode. For these the eval sends `think: false`. For every other
model the `think` field is not sent: Ollama rejects it for models without the
capability (for example `gemma3:1b`)."""

PROVIDERS = ("ollama", "gemini")
WARMUP_PROMPT = "Reply with the single word: ready."

GEN_RUN_NOTE = (
    "Answers are generated text. The golden set the questions come from is "
    "LLM-labelled (Claude), not human-verified."
)

# ---------------------------------------------------------------------------
# Prompt registry
# ---------------------------------------------------------------------------

PROMPT_V1 = (
    "You are a medical AI research assistant. "
    "Based on the following evidence from research papers, answer the question. "
    "Do not give personal medical advice. Cite specific papers where relevant.\n\n"
    "Question: {question}\n\nEvidence:\n{evidence}\n\nAnswer:"
)
"""Frozen copy of the app's answer prompt at the start of Phase 11. Never edit it."""

PROMPT_V1_SHA256 = "5e940cbed8105d9bc4085891d5d74e4f949c6290e29eb633a05ac74f7260eaa7"

PROMPT_V2 = (
    "Answer the question using only the evidence below. "
    "Do not give personal medical advice.\n\n"
    "Rules:\n"
    "- Write a short answer of 2 to 4 sentences.\n"
    "- End every sentence with the number of the evidence item it comes from, "
    "like [1] or [3].\n"
    "- Use only facts that are written in the evidence. Add nothing else.\n"
    "- If the evidence does not answer the question, write only this sentence: "
    "The provided papers do not cover this question.\n\n"
    "Question: {question}\n\nEvidence:\n{evidence}\n\nAnswer:"
)
"""Frozen copy of the app's answer prompt after Phase 11, T8 (draft d1). Never edit."""

PROMPT_V2_SHA256 = "970b9137bc6b11d11209ea6877a11c4dbe0a2b27315455a2471d9d62d197fc10"

PROMPTS: dict[str, str] = {"v1": PROMPT_V1, "v2": PROMPT_V2}
"""Prompt name to template text. Add a version by adding one entry; keep the old."""


OCC_PROMPT_NAME = "occ"
"""The OCC-RAG layout (`app/workflow/occ_format.py`). It is not a template of `PROMPTS`:
the layout is built by `build_occ_prompt`, and the model writes its own reasoning and
status word. Its hash covers the two layout templates."""

OCC_PROMPT_SHA256 = hashlib.sha256(
    (OCC_PROMPT_TEMPLATE + "\n--\n" + OCC_SOURCE_TEMPLATE).encode("utf-8")
).hexdigest()

PROMPT_CHOICES: tuple[str, ...] = (*sorted(PROMPTS), OCC_PROMPT_NAME)
"""Every value `--prompt` accepts."""


def prompt_sha256(template: str) -> str:
    """Hash of a prompt template, recorded in every run's meta."""
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


def resolve_prompt(name: str) -> str:
    """The template for a registry name; `RunError` for an unknown name."""
    try:
        return PROMPTS[name]
    except KeyError:
        raise RunError(
            f"unknown prompt {name!r}; known prompts: {', '.join(sorted(PROMPTS))}"
        ) from None


# ---------------------------------------------------------------------------
# Generator spec and services
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeneratorSpec:
    """`provider:model`, plus the settings the eval sends with it.

    `think` is `False` for a model with a thinking mode and `None` (not sent) for the
    rest. `num_ctx` is the Ollama context window (`None` for other providers).
    `options` are the per-call options (`seed` for Ollama, nothing for Gemini, whose
    client takes only a temperature).
    """

    provider: str
    model: str
    think: bool | None = None
    num_ctx: int | None = None
    options: Mapping[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"


def ollama_think_for(model: str) -> bool | None:
    """`False` (thinking off) for a Qwen3 model, `None` (field not sent) otherwise."""
    return False if model.lower().startswith(THINKING_MODEL_PREFIXES) else None


def parse_generator(value: str) -> GeneratorSpec:
    """`ollama:qwen3:0.6b` -> provider `ollama`, model `qwen3:0.6b`.

    The split is at the first colon, so a model tag keeps its own colon.
    """
    provider, sep, model = value.partition(":")
    provider = provider.strip().lower()
    model = model.strip()
    if not sep or not model:
        raise RunError(f"generator must be 'provider:model', got {value!r}")
    if provider not in PROVIDERS:
        raise RunError(
            f"unknown generator provider {provider!r}; expected one of "
            f"{', '.join(PROVIDERS)}"
        )
    if provider == "ollama":
        num_ctx = int(os.environ.get("OLLAMA_NUM_CTX") or DEFAULT_NUM_CTX)
        return GeneratorSpec(
            provider,
            model,
            think=ollama_think_for(model),
            num_ctx=num_ctx,
            options={"seed": GENERATION_SEED},
        )
    return GeneratorSpec(provider, model)


def _default_client() -> AsyncQdrantClient:
    from app.retrieval.client import get_async_client

    return get_async_client()


def _default_generator(spec: GeneratorSpec) -> Any:
    """The app's own provider class for `spec`, built like the app's factory does."""
    if spec.provider == "ollama":
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        return OllamaClient(
            base_url, spec.model, think=spec.think, num_ctx=spec.num_ctx
        )
    return GeminiClient(spec.model)


def _default_git(args: Sequence[str]) -> str:
    from scripts.sync_golden import run_git

    return run_git(args)


@dataclass
class GenerationServices:
    """Everything that touches the outside world, replaceable in tests."""

    git: GitRunner = _default_git
    client_factory: Callable[[], AsyncQdrantClient] = _default_client
    generator_factory: Callable[[GeneratorSpec], Any] = _default_generator


# ---------------------------------------------------------------------------
# Run model and JSON
# ---------------------------------------------------------------------------


class GenRunFormatError(ValueError):
    """A generation run file is unreadable or does not match the layout."""


@dataclass(frozen=True)
class AnswerRecord:
    """One question's answer: evidence ids, text, times and the citation-rule result.

    `evidence` holds `(paper_id, chunk_index)` in prompt order, after the budget guard:
    the marker `[n]` in the answer points at `evidence[n - 1]`. `first_token_ms` and
    `total_ms` are milliseconds from the start of the call. `occ_status` and
    `references` are set only for an OCC run (`--prompt occ`): the status word the model
    wrote and the evidence numbers behind the `[n]` markers. Its reasoning is never
    stored here: it quotes paper text.
    """

    id: str
    type: QuestionType
    evidence: tuple[tuple[str, int], ...]
    answer: str
    first_token_ms: float
    total_ms: float
    citation_check: dict[str, Any]
    occ_status: str | None = None
    references: tuple[int, ...] | None = None


@dataclass(frozen=True)
class GenRun:
    """A whole generation run: meta (a plain dict) and one record per question."""

    meta: dict[str, Any]
    questions: tuple[AnswerRecord, ...] = ()

    @property
    def name(self) -> str:
        return str(self.meta["name"])


def citation_summary(check: CitationCheck) -> dict[str, Any]:
    """The citation-rule result as stored in the run file (no sentence text)."""
    return {
        "status": check.status,
        "says_not_covered": check.says_not_covered,
        "cited_numbers": list(check.cited_numbers),
        "bad_numbers": list(check.bad_numbers),
        "uncited_paragraphs": list(check.uncited_paragraphs),
    }


def _answer_to_json(record: AnswerRecord) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": record.id,
        "type": record.type.value,
        "evidence": [[paper_id, index] for paper_id, index in record.evidence],
        "answer": record.answer,
        "first_token_ms": record.first_token_ms,
        "total_ms": record.total_ms,
        "citation_check": record.citation_check,
    }
    if record.occ_status is not None:
        data["occ_status"] = record.occ_status
        data["references"] = list(record.references or ())
    return data


def gen_run_to_json(run: GenRun) -> str:
    """Serialise a run: a small header, then one question per line (diff-friendly)."""
    head_text = json.dumps(run.meta, indent=2, ensure_ascii=False)
    head_text = f'{{\n  "meta": {head_text.replace(chr(10), chr(10) + "  ")}'
    lines = [json.dumps(_answer_to_json(q), ensure_ascii=False) for q in run.questions]
    body = ",\n".join(f"    {line}" for line in lines)
    return f'{head_text},\n  "questions": [\n{body}\n  ]\n}}\n'


def save_gen_run(run: GenRun, path: Path | str) -> None:
    """Write `run` to `path` once, through a temporary file in the same directory.

    The target either appears complete or not at all.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        temporary.write_text(gen_run_to_json(run), encoding="utf-8", newline="\n")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def load_gen_run(path: Path | str) -> GenRun:
    """Read a finished run file; errors name the file. A partial run is refused."""
    run = _read_gen_run(Path(path))
    if run.meta.get("partial"):
        raise GenRunFormatError(
            f"{path}: an unfinished (partial) run, not a result; run the same "
            "generate command again to finish it"
        )
    return run


def _read_gen_run(source: Path) -> GenRun:
    """Parse a run file written by `save_gen_run`, finished or partial."""
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GenRunFormatError(f"{source}: invalid JSON: {exc.msg}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("meta"), dict):
        raise GenRunFormatError(f"{source}: needs an object with a 'meta' object")
    questions: list[AnswerRecord] = []
    try:
        for position, raw in enumerate(data["questions"]):
            try:
                questions.append(
                    AnswerRecord(
                        id=str(raw["id"]),
                        type=QuestionType(raw["type"]),
                        evidence=tuple((str(p), int(i)) for p, i in raw["evidence"]),
                        answer=str(raw["answer"]),
                        first_token_ms=float(raw["first_token_ms"]),
                        total_ms=float(raw["total_ms"]),
                        citation_check=dict(raw["citation_check"]),
                        occ_status=(
                            str(raw["occ_status"]) if "occ_status" in raw else None
                        ),
                        references=(
                            tuple(int(n) for n in raw["references"])
                            if "occ_status" in raw
                            else None
                        ),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise GenRunFormatError(
                    f"{source}: questions[{position}]: {exc}"
                ) from exc
    except (KeyError, TypeError) as exc:
        raise GenRunFormatError(f"{source}: bad 'questions': {exc}") from exc
    return GenRun(meta=dict(data["meta"]), questions=tuple(questions))


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerateOptions:
    name: str
    generator: str
    prompt: str
    retrieval_run: str = DEFAULT_RETRIEVAL_RUN
    top_k: int = DEFAULT_TOP_K
    questions: tuple[str, ...] = ()
    golden_path: Path = DEFAULT_GOLDEN
    runs_dir: Path = DEFAULT_RUNS_DIR
    out_dir: Path = DEFAULT_GEN_RUNS_DIR
    budget_tokens: int = DEFAULT_EVIDENCE_BUDGET_TOKENS
    force: bool = False
    dump_reasoning: Path | None = None
    """OCC runs only: a folder outside the repository that receives the reasoning."""


def run_path(options: GenerateOptions) -> Path:
    return options.out_dir / f"{options.name}.json"


def partial_path(options: GenerateOptions) -> Path:
    """Where the finished answers of an unfinished run are kept."""
    return options.out_dir / f"{options.name}.partial.json"


def _select_entries(
    entries: Sequence[GoldenEntry], wanted: Iterable[str]
) -> list[GoldenEntry]:
    """All entries, or the requested ids in golden order; unknown ids are an error."""
    ids = list(wanted)
    if not ids:
        return list(entries)
    known = {entry.id for entry in entries}
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise RunError(f"unknown question id(s): {', '.join(unknown)}")
    chosen = set(ids)
    return [entry for entry in entries if entry.id in chosen]


def _citation(ref: tuple[str, int], chunk: ChunkPayload, hit_section: str) -> Citation:
    """The citation the app would hold for this chunk (same fields as `search`)."""
    return Citation(
        title=chunk.title,
        authors=list(chunk.authors),
        year=chunk.year or 0,
        doi=chunk.doi,
        excerpt=chunk.text,
        paper_id=ref[0],
        section=chunk.section or hit_section,
        page=chunk.page,
        chunk_index=ref[1],
    )


async def _answer(
    generator: Any, prompt_text: str, options: Mapping[str, Any]
) -> tuple[str, float, float]:
    """Stream one answer: `(text, first_token_ms, total_ms)`."""
    started = time.perf_counter()
    first: float | None = None
    parts: list[str] = []
    async for token in generator.stream(prompt_text, **options):
        if first is None and token:
            first = time.perf_counter()
        parts.append(token)
    finished = time.perf_counter()
    text = "".join(parts).strip()
    first_ms = ((first if first is not None else finished) - started) * 1000.0
    return text, round(first_ms, 1), round((finished - started) * 1000.0, 1)


def is_occ_prompt(name: str) -> bool:
    return name == OCC_PROMPT_NAME


def occ_spec(spec: GeneratorSpec) -> GeneratorSpec:
    """The spec for an OCC run: the output cap is sent and `think` is not."""
    if spec.provider != "ollama":
        raise RunError(
            f"the {OCC_PROMPT_NAME!r} prompt needs an ollama generator, got "
            f"{spec.label!r}"
        )
    return replace(
        spec, think=None, options={**spec.options, "num_predict": OCC_NUM_PREDICT}
    )


def _meta(
    options: GenerateOptions,
    spec: GeneratorSpec,
    retrieval: RunRecord,
    golden_sha: str,
    git: str,
    question_ids: Sequence[str],
    sessions: int,
) -> dict[str, Any]:
    occ = is_occ_prompt(options.prompt)
    generator: dict[str, Any] = {
        "provider": spec.provider,
        "model": spec.model,
        "think": spec.think,
        "num_ctx": spec.num_ctx,
        "options": dict(spec.options),
        "seed": spec.options.get("seed"),
    }
    if occ:
        del generator["think"]  # the field is not sent to an OCC model
        generator["num_predict"] = spec.options["num_predict"]
    meta: dict[str, Any] = {
        "name": options.name,
        "note": GEN_RUN_NOTE,
        "created_utc": datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "generator": generator,
        "prompt": {
            "name": options.prompt,
            "sha256": (
                OCC_PROMPT_SHA256
                if occ
                else prompt_sha256(resolve_prompt(options.prompt))
            ),
        },
        "retrieval": {
            "run": retrieval.meta.name,
            "golden_sha256": golden_sha,
            "collection": retrieval.meta.config.get("collection"),
            "top_k": options.top_k,
            "score_kind": retrieval.meta.score_kind,
        },
        "evidence_budget_tokens": options.budget_tokens,
        "git_version": git,
        "question_count": len(question_ids),
        "subset": bool(options.questions),
        "sessions": sessions,
    }
    if occ:
        meta["answer_format"] = OCC_PROMPT_NAME
        meta["reference_rule_version"] = OCC_REFERENCE_RULE_VERSION
    return meta


async def _answer_question(
    generator: Any,
    spec: GeneratorSpec,
    options: GenerateOptions,
    entry: GoldenEntry,
    refs: Sequence[tuple[tuple[str, int], str]],
    payloads: Mapping[tuple[str, int], ChunkPayload],
    *,
    failure_hint: str,
) -> tuple[AnswerRecord, OccAnswer | None]:
    """Build one prompt, time its answer and record it; `RunError` names the question.

    The second value is the parsed OCC output (with the reasoning), `None` otherwise.
    """
    occ = is_occ_prompt(options.prompt)
    citations = [_citation(ref, payloads[ref], section) for ref, section in refs]
    if occ:
        prompt = build_occ_prompt(
            entry.question, citations, budget_tokens=options.budget_tokens
        )
    else:
        prompt = build_generation_prompt(
            entry.question,
            citations,
            template=resolve_prompt(options.prompt),
            budget_tokens=options.budget_tokens,
        )
    try:
        text, first_ms, total_ms = await _answer(generator, prompt.text, spec.options)
    except Exception as exc:
        raise RunError(
            f"{entry.id}: generation failed: {type(exc).__name__}: {exc}{failure_hint}"
        ) from exc
    if not text:
        raise RunError(
            f"{entry.id}: the generator returned an empty answer{failure_hint}"
        )
    parsed: OccAnswer | None = None
    if occ:
        parsed = parse_occ_output(text, prompt.evidence_count)
        text = parsed.answer
    check = check_citations(text, prompt.evidence_count)
    record = AnswerRecord(
        id=entry.id,
        type=entry.type,
        evidence=tuple(ref for ref, _ in refs[: prompt.evidence_count]),
        answer=text,
        first_token_ms=first_ms,
        total_ms=total_ms,
        citation_check=citation_summary(check),
        occ_status=parsed.status if parsed else None,
        references=parsed.references if parsed else None,
    )
    return record, parsed


def _require_outside_repo(directory: Path) -> Path:
    resolved = directory.resolve()
    if resolved == REPO_ROOT or resolved.is_relative_to(REPO_ROOT):
        raise RunError(
            f"--dump-reasoning folder {resolved} is inside the repository; the "
            "reasoning quotes paper text, so the folder must be outside the "
            "repository (for example a scratchpad)."
        )
    return resolved


# ---------------------------------------------------------------------------
# Resume: the partial run file and the reasoning dump
# ---------------------------------------------------------------------------


def _resume_settings(
    options: GenerateOptions,
    spec: GeneratorSpec,
    golden_sha: str,
    question_ids: Sequence[str],
) -> dict[str, Any]:
    """What every session of one run must share, under the names the errors print."""
    occ = is_occ_prompt(options.prompt)
    return {
        "generator": {
            "provider": spec.provider,
            "model": spec.model,
            "think": spec.think,
            "num_ctx": spec.num_ctx,
            "options": dict(spec.options),
        },
        "prompt": options.prompt,
        "prompt_sha256": (
            OCC_PROMPT_SHA256 if occ else prompt_sha256(resolve_prompt(options.prompt))
        ),
        "reference_rule_version": OCC_REFERENCE_RULE_VERSION if occ else None,
        "retrieval_run": options.retrieval_run,
        "golden_sha256": golden_sha,
        "top_k": options.top_k,
        "evidence_budget_tokens": options.budget_tokens,
        "questions": list(question_ids),
    }


def _load_partial(
    source: Path, settings: Mapping[str, Any]
) -> tuple[list[AnswerRecord], int]:
    """The answers saved by earlier sessions, and the number of those sessions.

    No file means a fresh start. A file written with other settings, or one that cannot
    be read, is a `RunError`: it is never replaced without `--force`.
    """
    if not source.exists():
        return [], 0
    try:
        run = _read_gen_run(source)
        stored = dict(run.meta["settings"])
        sessions = int(run.meta["sessions"])
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise RunError(
            f"{source} cannot be read as a partial run ({exc}); --force discards it "
            "and starts over"
        ) from exc
    changed = [name for name, value in settings.items() if stored.get(name) != value]
    if changed:
        raise RunError(
            f"{source} was written with other settings; different: "
            f"{', '.join(changed)}. Use the same settings to resume, or add --force to "
            "discard it and start over."
        )
    ids = [record.id for record in run.questions]
    if len(set(ids)) != len(ids) or not set(ids) <= set(settings["questions"]):
        raise RunError(
            f"{source} holds repeated or unknown question ids; --force discards it "
            "and starts over"
        )
    return list(run.questions), sessions


def _save_partial(
    target: Path,
    name: str,
    settings: Mapping[str, Any],
    records: Sequence[AnswerRecord],
    sessions: int,
) -> None:
    meta = {
        "name": name,
        "partial": True,
        "note": GEN_RUN_NOTE,
        "sessions": sessions,
        "settings": dict(settings),
    }
    save_gen_run(GenRun(meta=meta, questions=tuple(records)), target)


def _trim_reasoning(target: Path, keep: set[str]) -> int:
    """Keep one dump line per saved answer; returns how many of `keep` have one.

    Drops the line of an answer that was never saved (a crash between the two writes),
    a line cut off by a crash, and everything on a fresh start (`keep` empty).
    """
    if not target.exists():
        return 0
    kept: dict[str, str] = {}
    # Split on "\n" only: the reasoning may hold other Unicode line separators.
    for line in target.read_text(encoding="utf-8", errors="replace").split("\n"):
        try:
            question_id = str(json.loads(line)["id"])
        except ValueError, KeyError, TypeError:
            continue
        if question_id in keep:
            kept.setdefault(question_id, line)
    if not kept:
        target.unlink()
        return 0
    temporary = target.with_name(target.name + ".tmp")
    try:
        temporary.write_text(
            "".join(f"{line}\n" for line in kept.values()),
            encoding="utf-8",
            newline="\n",
        )
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return len(kept)


def _append_reasoning(target: Path, question_id: str, parsed: OccAnswer) -> None:
    """One JSON line per question: id, status, references, reasoning."""
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(
        {
            "id": question_id,
            "status": parsed.status,
            "references": list(parsed.references),
            "reasoning": parsed.reasoning,
        },
        ensure_ascii=False,
    )
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")


def _resume_hint(options: GenerateOptions, saved: int) -> str:
    """The end of a failure message: what is saved and how to go on."""
    if not saved:
        return ""
    if run_path(options).exists():
        how = (
            f"to resume, move the older {run_path(options).name} away and run the "
            "command again without --force"
        )
    elif options.force:
        how = "run the command again without --force to resume"
    else:
        how = "run the same command again to resume"
    return f" ({saved} answers are saved in {partial_path(options)}; {how})"


async def generate_command(
    options: GenerateOptions, services: GenerationServices
) -> list[str]:
    """Run the generator over the golden questions; returns the lines to print."""
    if options.top_k < 1:
        raise RunError(f"top_k must be >= 1, got {options.top_k}")
    occ = is_occ_prompt(options.prompt)
    if not occ:
        resolve_prompt(options.prompt)  # refuse an unknown prompt before any work
    spec = parse_generator(options.generator)
    reasoning_folder: Path | None = None
    if options.dump_reasoning is not None:
        if not occ:
            raise RunError(
                f"--dump-reasoning needs --prompt {OCC_PROMPT_NAME}: only OCC "
                "models write reasoning"
            )
        reasoning_folder = _require_outside_repo(options.dump_reasoning)
    if occ:
        spec = occ_spec(spec)
    target = run_path(options)
    partial = partial_path(options)
    if target.exists() and not options.force:
        unfinished = (
            f"; {partial.name} holds an unfinished newer run, move {target.name} away "
            "to resume it"
            if partial.exists()
            else ""
        )
        raise RunError(f"{target} already exists (--force overwrites it){unfinished}")

    golden_sha = golden_sha256(options.golden_path)
    entries = _select_entries(load_golden(options.golden_path), options.questions)
    if not entries:
        raise RunError(f"{options.golden_path} contains no entries")
    # Refuses a retrieval run made on another golden file.
    (retrieval,) = load_runs(
        [options.retrieval_run], options.runs_dir, golden_sha, options.golden_path
    )
    stored = {q.id: q for q in retrieval.questions}
    missing = [e.id for e in entries if e.id not in stored]
    if missing:
        raise RunError(
            f"retrieval run {retrieval.meta.name!r} has no hits for: "
            + ", ".join(missing)
        )
    collection = retrieval.meta.config.get("collection")
    if not isinstance(collection, str) or not collection:
        raise RunError(f"retrieval run {retrieval.meta.name!r} names no collection")

    question_ids = [e.id for e in entries]
    settings = _resume_settings(options, spec, golden_sha, question_ids)
    saved, earlier_sessions = (
        ([], 0) if options.force else _load_partial(partial, settings)
    )

    refs_per_question: dict[str, list[tuple[tuple[str, int], str]]] = {}
    for entry in entries:
        hits = stored[entry.id].hits[: options.top_k]
        if not hits:
            raise RunError(f"{entry.id}: retrieval run stored no hits")
        refs_per_question[entry.id] = [
            ((h.paper_id, h.chunk_index), h.section) for h in hits
        ]

    client = services.client_factory()
    try:
        payloads = await fetch_chunk_payloads(
            client,
            collection,
            {ref for refs in refs_per_question.values() for ref, _ in refs},
        )
    finally:
        close = getattr(client, "close", None)
        if close is not None:
            await close()
    absent = sorted(
        {
            f"{ref[0]}:{ref[1]}"
            for refs in refs_per_question.values()
            for ref, _ in refs
            if ref not in payloads
        }
    )
    if absent:
        raise RunError(
            f"chunks missing in collection {collection!r} (stale index?): "
            + ", ".join(absent)
        )

    records: list[AnswerRecord] = list(saved)
    done = {record.id for record in records}
    pending = [entry for entry in entries if entry.id not in done]
    sessions = earlier_sessions
    dump = (
        reasoning_folder / f"{options.name}_reasoning.jsonl"
        if reasoning_folder is not None
        else None
    )
    if saved:
        logger.info(
            "resuming %s: %d of %d answers are saved, %d to generate",
            options.name,
            len(saved),
            len(entries),
            len(pending),
        )

    def clear_replaced_files() -> None:
        """Drop what this session replaces. Called only once it is able to go on."""
        if options.force:
            partial.unlink(missing_ok=True)
        if dump is None:
            return
        in_dump = _trim_reasoning(dump, done)
        if in_dump < len(done):
            logger.warning(
                "%s holds the reasoning of only %d of the %d saved answers",
                dump,
                in_dump,
                len(done),
            )

    if not pending:  # every answer is saved: no model is needed, only the final file
        clear_replaced_files()
    else:
        warmup_prompt = OCC_WARMUP_PROMPT if occ else WARMUP_PROMPT
        async with services.generator_factory(spec) as generator:
            # One warm-up call so model loading is not part of the first timed answer.
            try:
                async for _ in generator.stream(warmup_prompt, **spec.options):
                    pass
            except Exception as exc:
                raise RunError(
                    f"warm-up call to {spec.label} failed: {type(exc).__name__}: {exc}"
                ) from exc
            clear_replaced_files()
            for entry in pending:
                record, parsed = await _answer_question(
                    generator,
                    spec,
                    options,
                    entry,
                    refs_per_question[entry.id],
                    payloads,
                    failure_hint=_resume_hint(options, len(records)),
                )
                records.append(record)
                sessions = earlier_sessions + 1  # this process added an answer
                # Reasoning first: a crash between the two writes leaves an extra
                # dump line, which the next session removes, never a missing one.
                if dump is not None and parsed is not None:
                    _append_reasoning(dump, entry.id, parsed)
                _save_partial(partial, options.name, settings, records, sessions)
                logger.info(
                    "%s (%d of %d): %d evidence, first token %.0f ms, total %.0f ms, "
                    "rule %s",
                    entry.id,
                    len(records),
                    len(entries),
                    len(record.evidence),
                    record.first_token_ms,
                    record.total_ms,
                    record.citation_check["status"],
                )

    by_id = {record.id: record for record in records}
    run = GenRun(
        meta=_meta(
            options,
            spec,
            retrieval,
            golden_sha,
            git_version(services.git),
            question_ids,
            sessions,
        ),
        questions=tuple(by_id[question_id] for question_id in question_ids),
    )
    lines = summary_lines(run, target)
    if saved:
        lines.append(
            f"resumed: {len(saved)} answers were saved by earlier runs of this "
            f"command ({sessions} sessions in total)"
        )
    if dump is not None:
        lines.append(f"reasoning written to {dump}")
    save_gen_run(run, target)
    partial.unlink(missing_ok=True)
    return lines


def summary_lines(run: GenRun, path: Path) -> list[str]:
    """A few lines for the terminal: where the run went and how the rule came out."""
    counts: dict[str, int] = {}
    for record in run.questions:
        status = str(record.citation_check["status"])
        counts[status] = counts.get(status, 0) + 1
    totals = sorted(r.total_ms for r in run.questions)
    median = totals[len(totals) // 2]
    generator = run.meta["generator"]
    lines = [
        f"wrote {path} ({len(run.questions)} answers, "
        f"{generator['provider']}:{generator['model']}, "
        f"prompt {run.meta['prompt']['name']})",
        "citation rule: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())),
        f"answer time: median {median:.0f} ms",
    ]
    statuses: dict[str, int] = {}
    for record in run.questions:
        if record.occ_status is not None:
            statuses[record.occ_status] = statuses.get(record.occ_status, 0) + 1
    if statuses:
        counted = ", ".join(f"{k} {v}" for k, v in sorted(statuses.items()))
        lines.insert(2, f"occ status: {counted}")
    return lines


__all__ = [
    "OCC_PROMPT_NAME",
    "OCC_PROMPT_SHA256",
    "PROMPTS",
    "PROMPT_CHOICES",
    "PROMPT_V1",
    "PROMPT_V1_SHA256",
    "PROMPT_V2",
    "PROMPT_V2_SHA256",
    "AnswerRecord",
    "GenRun",
    "GenRunFormatError",
    "GenerateOptions",
    "GenerationServices",
    "GeneratorSpec",
    "generate_command",
    "load_gen_run",
    "parse_generator",
    "partial_path",
    "prompt_sha256",
    "save_gen_run",
]
