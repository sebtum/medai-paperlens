"""Tests for the generation runner (app.evaluation.generation, scripts.eval_generation).

Fakes only: an in-memory async Qdrant and a fake generator. No Qdrant, Ollama, Gemini
or network. `main()` runs its own event loop, so tests that call it are plain tests.
"""

import hashlib
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.evaluation.compare import QuestionRun, RunMeta, RunRecord, save_run
from app.evaluation.generation import (
    OCC_PROMPT_NAME,
    OCC_PROMPT_SHA256,
    PROMPT_CHOICES,
    PROMPT_V1,
    PROMPT_V1_SHA256,
    PROMPT_V2,
    PROMPT_V2_SHA256,
    PROMPTS,
    WARMUP_PROMPT,
    GenerateOptions,
    GenerationServices,
    GeneratorSpec,
    GenRunFormatError,
    _default_generator,
    generate_command,
    load_gen_run,
    occ_spec,
    ollama_think_for,
    parse_generator,
    prompt_sha256,
    save_gen_run,
    summary_lines,
)
from app.evaluation.golden import QuestionType, golden_sha256
from app.evaluation.metrics import RankedHit
from app.evaluation.runner import REPO_ROOT, RunError
from app.evaluation.target import fetch_chunk_payloads
from app.llm.ollama import OllamaClient
from app.models.query import Citation
from app.retrieval.ingestion import point_id
from app.workflow.generate import _PROMPT, build_generation_prompt
from app.workflow.occ_format import (
    OCC_NUM_PREDICT,
    OCC_REFERENCE_RULE_VERSION,
    OCC_TRUNCATED_ANSWER,
    OCC_WARMUP_PROMPT,
)
from scripts import eval_generation as cli

COLLECTION = "papers"
RETRIEVAL_RUN = "fake_retrieval"
GENERATOR = "ollama:qwen3:0.6b"

# Distinctive strings: if one of them shows up in a run file, chunk text leaked.
CHUNK_TEXT = {
    ("alpha", 0): "ALPHA-ZERO sentinel passage about beam search width.",
    ("alpha", 1): "ALPHA-ONE sentinel passage about the training schedule.",
    ("beta", 3): "BETA-THREE sentinel passage about calibration curves.",
}

GOLDEN_ROWS = [
    {"id": "q001", "question": "What beam size is used?", "type": "factual"},
    {"id": "q002", "question": "How is the model trained?", "type": "paraphrased"},
    {"id": "q003", "question": "What is the capital of France?", "type": "off_corpus"},
]


# ---------------------------------------------------------------------------
# Doubles and builders
# ---------------------------------------------------------------------------


def make_payload_point(
    paper_id: str, chunk_index: int, *, text: str, **extra: Any
) -> SimpleNamespace:
    payload: dict[str, Any] = {
        "paper_id": paper_id,
        "chunk_index": chunk_index,
        "section": f"Section {chunk_index}",
        "title": f"Title of {paper_id}",
        "authors": ["Doe, Jane", "Roe, Rich"],
        "year": 2024,
        "doi": "10.1000/xyz",
        "page": chunk_index + 2,
        "text": text,
    }
    payload.update(extra)
    return SimpleNamespace(id=point_id(paper_id, chunk_index), payload=payload)


class FakeQdrant:
    """The slice of `AsyncQdrantClient` the runner uses: `retrieve`."""

    def __init__(self, points: list[SimpleNamespace] | None = None) -> None:
        self.points = (
            points
            if points is not None
            else [make_payload_point(p, i, text=t) for (p, i), t in CHUNK_TEXT.items()]
        )
        self.retrieve_calls: list[dict[str, Any]] = []
        self.closed = False

    async def retrieve(self, **kwargs: Any) -> list[SimpleNamespace]:
        self.retrieve_calls.append(kwargs)
        wanted = set(kwargs["ids"])
        return [p for p in self.points if p.id in wanted]

    async def close(self) -> None:
        self.closed = True


class FakeGenerator:
    """Async context manager with `stream`; records every call (prompt and options)."""

    def __init__(
        self,
        *,
        answers: dict[str, str] | None = None,
        default: str = "The beam size is 5 [1]. It is fixed at test time [2].",
        fail_on: str | None = None,
        empty_on: str | None = None,
        fail_warm_up: bool = False,
    ) -> None:
        self.answers = answers or {}
        self.default = default
        self.fail_on = fail_on
        self.empty_on = empty_on
        self.fail_warm_up = fail_warm_up
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def __aenter__(self) -> FakeGenerator:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def stream(
        self, prompt: str | Sequence[Mapping[str, str]], **kwargs: Any
    ) -> AsyncIterator[str]:
        assert isinstance(prompt, str)
        self.calls.append((prompt, kwargs))
        if prompt == WARMUP_PROMPT:
            if self.fail_warm_up:
                raise ConnectionError("not loaded")
            yield "ready"
            return
        if self.fail_on and self.fail_on in prompt:
            raise ConnectionError("model went away")
        if self.empty_on and self.empty_on in prompt:
            yield "   "
            return
        text = self.default
        for marker, answer in self.answers.items():
            if marker in prompt:
                text = answer
        for word in text.split(" "):
            yield word + " "


def write_golden(path: Path, rows: list[dict[str, Any]] | None = None) -> str:
    lines = [json.dumps(row) for row in rows or GOLDEN_ROWS]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return golden_sha256(path)


def make_hits() -> list[RankedHit]:
    return [
        RankedHit("alpha", "Section 0", 0, "text", 0.98),
        RankedHit("alpha", "Section 1", 1, "text", 0.7),
        RankedHit("beta", "Section 3", 3, "text", 0.4),
    ]


def write_retrieval_run(
    runs_dir: Path, golden_sha: str, *, name: str = RETRIEVAL_RUN, hits: int = 3
) -> None:
    questions = tuple(
        QuestionRun(
            id=row["id"],
            type=QuestionType(row["type"]),
            hits=tuple(make_hits()[:hits]),
        )
        for row in GOLDEN_ROWS
    )
    meta = RunMeta(
        name=name,
        config={"collection": COLLECTION, "score_kind": "rerank"},
        golden_sha256=golden_sha,
        git_hash="abc1234",
        chunk_count=3,
    )
    save_run(RunRecord(meta=meta, questions=questions), runs_dir / f"{name}.json")


class Setup:
    """A tmp golden file, a stored retrieval run, a fake Qdrant and a fake generator."""

    def __init__(self, tmp_path: Path, **generator_kwargs: Any) -> None:
        self.golden = tmp_path / "golden.jsonl"
        self.runs_dir = tmp_path / "runs"
        self.out_dir = tmp_path / "out"
        self.golden_sha = write_golden(self.golden)
        write_retrieval_run(self.runs_dir, self.golden_sha)
        self.qdrant = FakeQdrant()
        self.generator = FakeGenerator(**generator_kwargs)
        self.specs: list[GeneratorSpec] = []
        self.services = GenerationServices(
            git=lambda args: "abc1234\n" if args[0] == "rev-parse" else "",
            client_factory=lambda: self.qdrant,  # type: ignore[arg-type, return-value]
            generator_factory=self._make_generator,
        )

    def _make_generator(self, spec: GeneratorSpec) -> FakeGenerator:
        self.specs.append(spec)
        return self.generator

    def options(self, **overrides: Any) -> GenerateOptions:
        params: dict[str, Any] = {
            "name": "test_run",
            "generator": GENERATOR,
            "prompt": "v1",
            "retrieval_run": RETRIEVAL_RUN,
            "top_k": 5,
            "golden_path": self.golden,
            "runs_dir": self.runs_dir,
            "out_dir": self.out_dir,
        }
        params.update(overrides)
        return GenerateOptions(**params)

    @property
    def run_file(self) -> Path:
        return self.out_dir / "test_run.json"


# ---------------------------------------------------------------------------
# Prompt registry
# ---------------------------------------------------------------------------


def test_prompt_v1_is_pinned() -> None:
    assert hashlib.sha256(PROMPT_V1.encode("utf-8")).hexdigest() == PROMPT_V1_SHA256
    assert prompt_sha256(PROMPTS["v1"]) == PROMPT_V1_SHA256
    assert PROMPT_V1_SHA256 == (
        "5e940cbed8105d9bc4085891d5d74e4f949c6290e29eb633a05ac74f7260eaa7"
    )


def test_prompt_v2_is_pinned() -> None:
    assert hashlib.sha256(PROMPT_V2.encode("utf-8")).hexdigest() == PROMPT_V2_SHA256
    assert prompt_sha256(PROMPTS["v2"]) == PROMPT_V2_SHA256
    assert PROMPT_V2_SHA256 == (
        "970b9137bc6b11d11209ea6877a11c4dbe0a2b27315455a2471d9d62d197fc10"
    )


def test_prompt_v2_is_the_apps_prompt() -> None:
    assert PROMPT_V2 == _PROMPT


def test_registry_has_v1_and_v2() -> None:
    assert set(PROMPTS) == {"v1", "v2"}


async def test_unknown_prompt_is_a_run_error(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    with pytest.raises(RunError, match="unknown prompt 'v9'"):
        await generate_command(setup.options(prompt="v9"), setup.services)


# ---------------------------------------------------------------------------
# Generator spec and the think / seed rules
# ---------------------------------------------------------------------------


def test_parse_generator_splits_at_the_first_colon() -> None:
    spec = parse_generator("ollama:qwen3:0.6b")
    assert (spec.provider, spec.model) == ("ollama", "qwen3:0.6b")
    gemini = parse_generator("gemini:gemini-3.5-flash-lite")
    assert (gemini.provider, gemini.model) == ("gemini", "gemini-3.5-flash-lite")
    assert gemini.options == {}


@pytest.mark.parametrize("value", ["qwen3:0.6b", "ollama:", "openai:gpt", ""])
def test_parse_generator_rejects_bad_specs(value: str) -> None:
    with pytest.raises(RunError):
        parse_generator(value)


def test_think_is_off_for_qwen3_and_not_sent_for_others() -> None:
    assert ollama_think_for("qwen3:0.6b") is False
    assert ollama_think_for("qwen3:1.7b") is False
    assert ollama_think_for("gemma3:1b") is None
    assert parse_generator("ollama:gemma3:1b").think is None


def test_the_ollama_request_has_think_false_for_qwen3_and_no_think_for_gemma() -> None:
    qwen = _default_generator(parse_generator("ollama:qwen3:0.6b"))
    gemma = _default_generator(parse_generator("ollama:gemma3:1b"))
    assert isinstance(qwen, OllamaClient) and isinstance(gemma, OllamaClient)
    _, qwen_payload = qwen._build_request("hi", stream=True, options={"seed": 0})
    _, gemma_payload = gemma._build_request("hi", stream=True, options={"seed": 0})
    assert qwen_payload["think"] is False
    assert "think" not in gemma_payload
    for payload in (qwen_payload, gemma_payload):
        assert payload["options"]["seed"] == 0
        assert "temperature" not in payload["options"]
        assert payload["options"]["num_ctx"] == 8192


async def test_seed_zero_is_sent_to_every_call_and_temperature_is_not(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path)
    await generate_command(setup.options(), setup.services)
    assert setup.generator.calls
    for _, kwargs in setup.generator.calls:
        assert kwargs == {"seed": 0}


# ---------------------------------------------------------------------------
# A normal run
# ---------------------------------------------------------------------------


async def test_run_meta_records_everything_the_plan_lists(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    lines = await generate_command(setup.options(), setup.services)

    run = load_gen_run(setup.run_file)
    meta = run.meta
    assert meta["name"] == "test_run"
    assert meta["generator"] == {
        "provider": "ollama",
        "model": "qwen3:0.6b",
        "think": False,
        "num_ctx": 8192,
        "options": {"seed": 0},
        "seed": 0,
    }
    assert meta["prompt"] == {"name": "v1", "sha256": PROMPT_V1_SHA256}
    assert meta["retrieval"] == {
        "run": RETRIEVAL_RUN,
        "golden_sha256": setup.golden_sha,
        "collection": COLLECTION,
        "top_k": 5,
        "score_kind": "rerank",
    }
    assert meta["evidence_budget_tokens"] == 4000
    assert meta["git_version"] == "abc1234"
    assert meta["question_count"] == 3
    assert "not human-verified" in meta["note"]
    assert lines[0].startswith("wrote ")
    assert setup.qdrant.closed


async def test_run_file_has_one_record_per_question_and_no_chunk_text(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path)
    await generate_command(setup.options(), setup.services)

    raw = setup.run_file.read_text(encoding="utf-8")
    for text in CHUNK_TEXT.values():
        assert text not in raw
    assert "Title of alpha" not in raw
    assert "Doe, Jane" not in raw

    run = load_gen_run(setup.run_file)
    assert [q.id for q in run.questions] == ["q001", "q002", "q003"]
    assert [q.type for q in run.questions] == [
        QuestionType.FACTUAL,
        QuestionType.PARAPHRASED,
        QuestionType.OFF_CORPUS,
    ]
    first = run.questions[0]
    assert first.evidence == (("alpha", 0), ("alpha", 1), ("beta", 3))
    assert first.answer == "The beam size is 5 [1]. It is fixed at test time [2]."
    assert 0 <= first.first_token_ms <= first.total_ms
    assert first.citation_check == {
        "status": "ok",
        "says_not_covered": False,
        "cited_numbers": [1, 2],
        "bad_numbers": [],
        "uncited_paragraphs": [],
    }
    # Evidence cost is one Qdrant read for all questions, not one per question.
    assert len(setup.qdrant.retrieve_calls) == 1


async def test_the_prompt_is_the_apps_builder_with_the_v1_template(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path)
    await generate_command(setup.options(), setup.services)

    prompt_text, _ = setup.generator.calls[1]  # call 0 is the warm-up
    citations = [
        # the same fields the app's search puts on a Citation
        Citation(
            title=f"Title of {p}",
            authors=["Doe, Jane", "Roe, Rich"],
            year=2024,
            doi="10.1000/xyz",
            excerpt=CHUNK_TEXT[(p, i)],
            paper_id=p,
            section=f"Section {i}",
            page=i + 2,
            chunk_index=i,
        )
        for p, i in [("alpha", 0), ("alpha", 1), ("beta", 3)]
    ]
    expected = build_generation_prompt(
        "What beam size is used?", citations, template=PROMPT_V1
    )
    assert prompt_text == expected.text
    assert "[1] Title of alpha — Section 0 (p. 2)" in prompt_text


async def test_warm_up_comes_before_the_timed_calls(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    await generate_command(setup.options(), setup.services)
    prompts = [p for p, _ in setup.generator.calls]
    assert prompts[0] == WARMUP_PROMPT
    assert prompts.count(WARMUP_PROMPT) == 1
    assert len(prompts) == 1 + 3


async def test_top_k_cuts_the_stored_hits(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    await generate_command(setup.options(top_k=2), setup.services)
    run = load_gen_run(setup.run_file)
    assert run.questions[0].evidence == (("alpha", 0), ("alpha", 1))
    assert run.meta["retrieval"]["top_k"] == 2


async def test_budget_guard_drops_whole_items_and_the_file_lists_only_the_rest(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path)
    # Small enough that only the top item fits (it is always kept).
    await generate_command(setup.options(budget_tokens=1), setup.services)
    run = load_gen_run(setup.run_file)
    assert run.questions[0].evidence == (("alpha", 0),)
    # The marker numbers are checked against the surviving count: [2] is now bad.
    assert run.questions[0].citation_check["status"] == "bad_marker"
    assert run.questions[0].citation_check["bad_numbers"] == [2]


async def test_questions_subset_keeps_golden_order(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    await generate_command(setup.options(questions=("q003", "q001")), setup.services)
    run = load_gen_run(setup.run_file)
    assert [q.id for q in run.questions] == ["q001", "q003"]
    assert run.meta["subset"] is True
    assert run.meta["question_count"] == 2


async def test_unknown_question_id_is_refused(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    with pytest.raises(RunError, match="q999"):
        await generate_command(setup.options(questions=("q999",)), setup.services)
    assert not setup.run_file.exists()


async def test_not_covered_answer_is_recorded_by_the_citation_rule(
    tmp_path: Path,
) -> None:
    setup = Setup(
        tmp_path,
        answers={
            "capital of France": "The provided papers do not cover this question."
        },
    )
    await generate_command(setup.options(), setup.services)
    run = load_gen_run(setup.run_file)
    assert run.questions[2].citation_check["status"] == "not_covered"


async def test_existing_run_file_is_not_overwritten_without_force(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path)
    await generate_command(setup.options(), setup.services)
    before = setup.run_file.read_text(encoding="utf-8")
    with pytest.raises(RunError, match="already exists"):
        await generate_command(setup.options(), setup.services)
    assert setup.run_file.read_text(encoding="utf-8") == before
    await generate_command(setup.options(force=True), setup.services)


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------


async def test_golden_hash_mismatch_stops_before_any_call(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    write_retrieval_run(setup.runs_dir, "0" * 64)
    with pytest.raises(RunError, match="golden sha256"):
        await generate_command(setup.options(), setup.services)
    assert setup.generator.calls == []
    assert not setup.run_file.exists()


async def test_empty_answer_fails_the_run_with_the_question_id(tmp_path: Path) -> None:
    setup = Setup(tmp_path, empty_on="How is the model trained?")
    with pytest.raises(RunError, match="q002: the generator returned an empty answer"):
        await generate_command(setup.options(), setup.services)
    assert not setup.out_dir.exists() or not list(setup.out_dir.iterdir())


async def test_generation_error_fails_the_run_and_leaves_no_file(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path, fail_on="How is the model trained?")
    with pytest.raises(RunError, match="q002: generation failed: ConnectionError"):
        await generate_command(setup.options(), setup.services)
    # q001 had been answered already, but nothing is written for a partial run.
    assert not setup.out_dir.exists() or not list(setup.out_dir.iterdir())


async def test_interrupted_run_leaves_no_file(tmp_path: Path) -> None:
    class Interrupted(FakeGenerator):
        async def stream(
            self, prompt: str | Sequence[Mapping[str, str]], **kwargs: Any
        ) -> AsyncIterator[str]:
            if isinstance(prompt, str) and "How is the model trained?" in prompt:
                raise KeyboardInterrupt
            async for token in super().stream(prompt, **kwargs):
                yield token

    setup = Setup(tmp_path)
    setup.generator = Interrupted()
    with pytest.raises(KeyboardInterrupt):
        await generate_command(setup.options(), setup.services)
    assert not setup.out_dir.exists() or not list(setup.out_dir.iterdir())


async def test_warm_up_failure_is_a_run_error(tmp_path: Path) -> None:
    setup = Setup(tmp_path, fail_warm_up=True)
    with pytest.raises(RunError, match="warm-up call"):
        await generate_command(setup.options(), setup.services)


async def test_missing_chunk_in_qdrant_is_a_run_error(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.qdrant.points = setup.qdrant.points[:2]
    with pytest.raises(RunError, match="beta:3"):
        await generate_command(setup.options(), setup.services)
    assert setup.generator.calls == []


async def test_question_without_stored_hits_is_a_run_error(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    write_retrieval_run(setup.runs_dir, setup.golden_sha, hits=0)
    with pytest.raises(RunError, match="stored no hits"):
        await generate_command(setup.options(), setup.services)


# ---------------------------------------------------------------------------
# Run file and payload extension
# ---------------------------------------------------------------------------


async def test_atomic_write_leaves_no_temporary_file(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    await generate_command(setup.options(), setup.services)
    assert sorted(p.name for p in setup.out_dir.iterdir()) == ["test_run.json"]


def test_load_gen_run_rejects_a_broken_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(GenRunFormatError, match="invalid JSON"):
        load_gen_run(bad)
    bad.write_text('{"meta": {}, "questions": [{"id": "q001"}]}', encoding="utf-8")
    with pytest.raises(GenRunFormatError, match=r"questions\[0\]"):
        load_gen_run(bad)


async def test_fetch_chunk_payloads_reads_the_prompt_fields() -> None:
    client = FakeQdrant(
        [
            make_payload_point("alpha", 0, text="some text"),
            make_payload_point(
                "alpha",
                1,
                text="more text",
                section="",
                page=True,
                authors="not a list",
                year="2024",
                doi=None,
            ),
        ]
    )
    found = await fetch_chunk_payloads(
        client,  # type: ignore[arg-type]
        COLLECTION,
        [("alpha", 0), ("alpha", 1)],
    )
    full = found[("alpha", 0)]
    assert (full.title, full.text) == ("Title of alpha", "some text")
    assert (full.section, full.page, full.year, full.doi) == (
        "Section 0",
        2,
        2024,
        "10.1000/xyz",
    )
    assert full.authors == ("Doe, Jane", "Roe, Rich")
    odd = found[("alpha", 1)]
    assert (odd.section, odd.page, odd.authors, odd.year, odd.doi) == (
        None,
        None,
        (),
        None,
        None,
    )
    asked = client.retrieve_calls[0]["with_payload"]
    for name in ("section", "page", "authors", "year", "doi"):
        assert name in asked


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_writes_a_run_and_prints_a_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    setup = Setup(tmp_path)
    code = cli.main(
        [
            "generate",
            "--name",
            "test_run",
            "--generator",
            GENERATOR,
            "--prompt",
            "v1",
            "--retrieval-run",
            RETRIEVAL_RUN,
            "--questions",
            "q001,q003",
            "--golden",
            str(setup.golden),
            "--runs-dir",
            str(setup.runs_dir),
            "--out-dir",
            str(setup.out_dir),
        ],
        services=setup.services,
        load_env=lambda: None,
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "wrote" in out and "citation rule:" in out
    assert [q.id for q in load_gen_run(setup.run_file).questions] == ["q001", "q003"]


def test_cli_returns_1_on_a_run_error(tmp_path: Path) -> None:
    setup = Setup(tmp_path, fail_on="What beam size")
    code = cli.main(
        [
            "generate",
            "--name",
            "test_run",
            "--generator",
            GENERATOR,
            "--prompt",
            "v1",
            "--retrieval-run",
            RETRIEVAL_RUN,
            "--golden",
            str(setup.golden),
            "--runs-dir",
            str(setup.runs_dir),
            "--out-dir",
            str(setup.out_dir),
        ],
        services=setup.services,
        load_env=lambda: None,
    )
    assert code == 1
    assert not setup.run_file.exists()


# ---------------------------------------------------------------------------
# OCC runs (--prompt occ, --dump-reasoning)
# ---------------------------------------------------------------------------

OCC_GENERATOR = "ollama:hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M"
REASONING_SENTINEL = "INVENTED-REASONING-SENTINEL"
OCC_QUOTE = '"an invented quote that is long enough"'
OCC_ANALYSIS = (
    f"The question asks for a value. {REASONING_SENTINEL}\n\n"
    f"- 1: states: {OCC_QUOTE}\n- 2, 3: do not mention it\n\n"
    "Draft: source 1 has the value.\n\n"
)
OCC_ANSWERABLE = OCC_ANALYSIS + "ANSWERABLE\n\nThe beam size is 5."
OCC_UNANSWERABLE = OCC_ANALYSIS + "UNANSWERABLE\n\nIgnored."
OCC_CUT_OFF = OCC_ANALYSIS + "The model keeps going and"


class OccFakeGenerator(FakeGenerator):
    """Returns raw OCC output; the not-covered question gets UNANSWERABLE."""

    def __init__(self, *, raw: str = OCC_ANSWERABLE, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.raw = raw

    async def stream(
        self, prompt: str | Sequence[Mapping[str, str]], **kwargs: Any
    ) -> AsyncIterator[str]:
        assert isinstance(prompt, str)
        self.calls.append((prompt, kwargs))
        if prompt == OCC_WARMUP_PROMPT:
            if self.fail_warm_up:
                raise ConnectionError("not loaded")
            yield "ready"
            return
        if self.fail_on and self.fail_on in prompt:
            raise ConnectionError("model went away")
        raw = OCC_UNANSWERABLE if "capital of France" in prompt else self.raw
        for index in range(0, len(raw), 9):
            yield raw[index : index + 9]


def occ_setup(tmp_path: Path, **kwargs: Any) -> Setup:
    setup = Setup(tmp_path)
    setup.generator = OccFakeGenerator(**kwargs)
    return setup


def cli_args(setup: Setup, *extra: str) -> list[str]:
    return [
        "generate",
        "--name",
        "test_run",
        "--generator",
        OCC_GENERATOR,
        "--prompt",
        "occ",
        "--retrieval-run",
        RETRIEVAL_RUN,
        "--questions",
        "q001,q003",
        "--golden",
        str(setup.golden),
        "--runs-dir",
        str(setup.runs_dir),
        "--out-dir",
        str(setup.out_dir),
        *extra,
    ]


def test_the_occ_prompt_is_a_choice_but_not_in_the_registry() -> None:
    assert set(PROMPTS) == {"v1", "v2"}
    assert OCC_PROMPT_NAME == "occ"
    assert "occ" in PROMPT_CHOICES
    assert PROMPT_CHOICES == ("v1", "v2", "occ")


def test_the_occ_prompt_hash_is_pinned() -> None:
    assert OCC_PROMPT_SHA256 == (
        "4239f2301aeef93d3ad6c7d760714d0a37535deabf1e10f02134ea5ece8594e8"
    )


def test_occ_spec_sends_the_cap_and_no_think_field() -> None:
    plain = parse_generator("ollama:qwen3:0.6b")
    assert plain.think is False
    spec = occ_spec(plain)
    assert spec.think is None
    assert spec.options == {"seed": 0, "num_predict": OCC_NUM_PREDICT}
    client = _default_generator(
        occ_spec(parse_generator("ollama:hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M"))
    )
    assert isinstance(client, OllamaClient)
    _, payload = client._build_request("hi", stream=True, options=spec.options)
    assert "think" not in payload
    assert payload["options"]["num_predict"] == 1536


def test_occ_spec_needs_an_ollama_generator() -> None:
    with pytest.raises(RunError, match="needs an ollama generator"):
        occ_spec(parse_generator("gemini:gemini-3.5-flash-lite"))


async def test_an_occ_run_records_meta_status_and_references(tmp_path: Path) -> None:
    setup = occ_setup(tmp_path)
    lines = await generate_command(
        setup.options(generator=OCC_GENERATOR, prompt="occ"), setup.services
    )
    run = load_gen_run(setup.run_file)

    meta = run.meta
    assert meta["prompt"] == {"name": "occ", "sha256": OCC_PROMPT_SHA256}
    assert meta["answer_format"] == "occ"
    assert meta["reference_rule_version"] == OCC_REFERENCE_RULE_VERSION
    assert meta["generator"]["num_predict"] == 1536
    assert meta["generator"]["options"] == {"seed": 0, "num_predict": 1536}
    assert "think" not in meta["generator"]
    assert meta["generator"]["model"] == "hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M"

    answered, off_corpus = run.questions[0], run.questions[2]
    assert answered.occ_status == "answerable"
    assert answered.references == (1,)
    assert answered.answer == "The beam size is 5. [1]"
    assert answered.citation_check["status"] == "ok"
    assert off_corpus.occ_status == "unanswerable"
    assert off_corpus.references == ()
    assert off_corpus.answer == "The provided papers do not cover this question."
    assert off_corpus.citation_check["status"] == "not_covered"
    assert any(line.startswith("occ status: answerable 2") for line in lines)


async def test_an_occ_run_file_has_no_reasoning_and_no_chunk_text(
    tmp_path: Path,
) -> None:
    setup = occ_setup(tmp_path)
    await generate_command(
        setup.options(generator=OCC_GENERATOR, prompt="occ"), setup.services
    )
    raw = setup.run_file.read_text(encoding="utf-8")
    assert REASONING_SENTINEL not in raw
    assert "invented quote" not in raw
    assert "<|source_start|>" not in raw
    assert "ANSWERABLE" not in raw
    assert "Draft:" not in raw
    for text in CHUNK_TEXT.values():
        assert text not in raw
    assert "Title of alpha" not in raw


async def test_an_occ_run_sends_the_occ_layout_and_the_cap_on_every_call(
    tmp_path: Path,
) -> None:
    setup = occ_setup(tmp_path)
    await generate_command(
        setup.options(generator=OCC_GENERATOR, prompt="occ"), setup.services
    )
    prompts = [p for p, _ in setup.generator.calls]
    assert prompts[0] == OCC_WARMUP_PROMPT  # the warm-up uses the OCC layout too
    assert prompts.count(OCC_WARMUP_PROMPT) == 1
    for prompt in prompts[1:]:
        assert prompt.startswith("<|query_start|>")
        assert "<|source_id|>1 Title of alpha — Section 0 (p. 2)" in prompt
    for _, kwargs in setup.generator.calls:
        assert kwargs == {"seed": 0, "num_predict": 1536}
    assert setup.specs[0].think is None


async def test_an_occ_run_with_a_qwen_generator_still_sends_no_think(
    tmp_path: Path,
) -> None:
    setup = occ_setup(tmp_path)
    await generate_command(setup.options(prompt="occ"), setup.services)
    assert setup.specs[0].think is None
    assert "think" not in load_gen_run(setup.run_file).meta["generator"]


async def test_an_output_without_a_status_word_is_recorded_not_failed(
    tmp_path: Path,
) -> None:
    setup = occ_setup(tmp_path, raw=OCC_CUT_OFF)
    await generate_command(
        setup.options(generator=OCC_GENERATOR, prompt="occ", questions=("q001",)),
        setup.services,
    )
    (record,) = load_gen_run(setup.run_file).questions
    assert record.occ_status == "truncated"
    assert record.answer == OCC_TRUNCATED_ANSWER
    assert record.references == ()


async def test_an_empty_occ_output_still_fails_the_run(tmp_path: Path) -> None:
    setup = occ_setup(tmp_path, raw="   ")
    with pytest.raises(RunError, match="q001: the generator returned an empty answer"):
        await generate_command(
            setup.options(generator=OCC_GENERATOR, prompt="occ"), setup.services
        )
    assert not setup.run_file.exists()


async def test_a_plain_run_has_no_occ_fields(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    await generate_command(setup.options(), setup.services)
    stored = json.loads(setup.run_file.read_text(encoding="utf-8"))
    assert "answer_format" not in stored["meta"]
    assert "reference_rule_version" not in stored["meta"]
    assert "think" in stored["meta"]["generator"]
    for question in stored["questions"]:
        assert "occ_status" not in question
        assert "references" not in question
    run = load_gen_run(setup.run_file)
    assert all(q.occ_status is None and q.references is None for q in run.questions)


async def test_occ_fields_survive_a_save_and_load(tmp_path: Path) -> None:
    setup = occ_setup(tmp_path)
    await generate_command(
        setup.options(generator=OCC_GENERATOR, prompt="occ"), setup.services
    )
    loaded = load_gen_run(setup.run_file)
    copy = tmp_path / "copy.json"
    save_gen_run(loaded, copy)
    assert copy.read_text(encoding="utf-8") == setup.run_file.read_text(
        encoding="utf-8"
    )
    assert summary_lines(loaded, copy)[2].startswith("occ status:")


# --- --dump-reasoning ---------------------------------------------------------


async def test_dump_reasoning_writes_the_reasoning_outside_the_run_file(
    tmp_path: Path,
) -> None:
    setup = occ_setup(tmp_path)
    folder = tmp_path / "dump"
    lines = await generate_command(
        setup.options(generator=OCC_GENERATOR, prompt="occ", dump_reasoning=folder),
        setup.services,
    )
    rows = [
        json.loads(line)
        for line in (folder / "test_run_reasoning.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [row["id"] for row in rows] == ["q001", "q002", "q003"]
    assert rows[0]["status"] == "answerable"
    assert rows[0]["references"] == [1]
    assert REASONING_SENTINEL in rows[0]["reasoning"]
    assert "ANSWERABLE" not in rows[0]["reasoning"]
    assert any("reasoning written to" in line for line in lines)
    assert REASONING_SENTINEL not in setup.run_file.read_text(encoding="utf-8")


@pytest.mark.parametrize("folder", ["inside", "root", "relative"])
def test_dump_reasoning_inside_the_repo_is_refused_with_exit_1(
    tmp_path: Path,
    folder: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = occ_setup(tmp_path)
    target = {
        "inside": str(REPO_ROOT / "data" / "tmp_reasoning_dump_test"),
        "root": str(REPO_ROOT),
        "relative": "data/tmp",
    }[folder]
    monkeypatch.chdir(REPO_ROOT)
    with caplog.at_level("ERROR"):
        code = cli.main(
            cli_args(setup, "--dump-reasoning", target),
            services=setup.services,
            load_env=lambda: None,
        )
    assert code == 1
    assert "outside the repository" in caplog.text
    assert not setup.run_file.exists()
    assert not setup.out_dir.exists() or not list(setup.out_dir.iterdir())
    assert setup.generator.calls == []  # refused before any model call
    assert not (REPO_ROOT / "data" / "tmp_reasoning_dump_test").exists()
    assert not (REPO_ROOT / "data" / "tmp").exists()


def test_dump_reasoning_outside_the_repo_works_through_the_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    setup = occ_setup(tmp_path)
    folder = tmp_path / "outside"
    code = cli.main(
        cli_args(setup, "--dump-reasoning", str(folder)),
        services=setup.services,
        load_env=lambda: None,
    )
    assert code == 0
    assert (folder / "test_run_reasoning.jsonl").exists()
    out = capsys.readouterr().out
    assert "reasoning written to" in out
    assert REASONING_SENTINEL not in out


async def test_dump_reasoning_needs_the_occ_prompt(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    with pytest.raises(RunError, match="--dump-reasoning needs --prompt occ"):
        await generate_command(
            setup.options(dump_reasoning=tmp_path / "dump"), setup.services
        )
    assert setup.generator.calls == []
    assert not (tmp_path / "dump").exists()


async def test_a_failed_occ_run_writes_no_reasoning(tmp_path: Path) -> None:
    setup = occ_setup(tmp_path, fail_on="How is the model trained?")
    folder = tmp_path / "dump"
    with pytest.raises(RunError, match="q002: generation failed"):
        await generate_command(
            setup.options(generator=OCC_GENERATOR, prompt="occ", dump_reasoning=folder),
            setup.services,
        )
    assert not folder.exists()
    assert not setup.run_file.exists()
