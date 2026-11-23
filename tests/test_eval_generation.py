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
    ollama_think_for,
    parse_generator,
    prompt_sha256,
)
from app.evaluation.golden import QuestionType, golden_sha256
from app.evaluation.metrics import RankedHit
from app.evaluation.runner import RunError
from app.evaluation.target import fetch_chunk_payloads
from app.llm.ollama import OllamaClient
from app.models.query import Citation
from app.retrieval.ingestion import point_id
from app.workflow.generate import _PROMPT, build_generation_prompt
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
