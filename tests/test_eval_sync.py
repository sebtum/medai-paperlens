"""Tests for the golden-set LangSmith sync (fake client, fake git, no network).

The second half covers `eval_generation upload`: the upload of a judged run.
"""

import datetime
import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import dotenv
import pytest
from qdrant_client import AsyncQdrantClient

from app.evaluation import langsmith_sync as ls_sync
from app.evaluation.generation import (
    DEFAULT_GEN_RUNS_DIR,
    AnswerRecord,
    GenerationServices,
    GenRun,
    load_gen_run,
    save_gen_run,
)
from app.evaluation.golden import (
    GoldenEntry,
    Label,
    QuestionType,
    golden_sha256,
    load_golden,
)
from app.evaluation.judge import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGEMENTS_DIR,
    JudgementRecord,
    Judgements,
    JudgeServices,
    JudgeVerdict,
    answer_sha256,
    judge_config_sha256,
    judgements_path,
    load_judgements,
    save_judgements,
)
from app.evaluation.langsmith_eval import (
    ScoreBook,
    StoredRow,
    UploadServices,
    make_stored_answer_target,
    make_stored_verdict_evaluators,
    upload_score_keys,
)
from app.evaluation.langsmith_sync import (
    DATASET_NAME,
    HASH_METADATA_KEY,
    LATEST_VERSION_TAG,
    GoldenInvalidError,
    GoldenNotCommittedError,
    SyncError,
    ensure_golden_committed,
    entry_to_example,
    example_id,
    git_short_hash,
    prepare_committed_golden,
    prepare_golden,
    sync_golden,
)
from app.evaluation.runner import DEFAULT_GOLDEN
from app.llm.gemini import GeminiClient
from app.llm.ollama import OllamaClient
from scripts import eval_generation as gen_script
from scripts import sync_golden as sync_script

AS_OF = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)


class FakeLangSmith:
    """In-memory stand-in for the slice of `langsmith.Client` the sync uses."""

    def __init__(
        self, *, datasets: dict[str, dict[uuid.UUID, dict[str, Any]]] | None = None
    ):
        # dataset name -> {example id -> {"inputs", "outputs", "metadata"}}
        self.datasets = datasets if datasets is not None else {}
        self.calls: list[tuple[str, Any]] = []
        self.tags: list[tuple[str, Any, str]] = []

    @property
    def writes(self) -> list[str]:
        reads = {"has_dataset", "list_examples", "read_dataset_version"}
        return [name for name, _ in self.calls if name not in reads]

    def has_dataset(
        self, *, dataset_name: str | None = None, dataset_id: Any = None
    ) -> bool:
        self.calls.append(("has_dataset", dataset_name))
        return dataset_name in self.datasets

    def create_dataset(self, dataset_name: str, **kwargs: Any) -> Any:
        self.calls.append(("create_dataset", dataset_name))
        self.datasets[dataset_name] = {}
        return SimpleNamespace(name=dataset_name)

    def list_examples(self, *, dataset_name: str | None = None, **kwargs: Any) -> Any:
        self.calls.append(("list_examples", dataset_name))
        assert dataset_name is not None
        return [
            SimpleNamespace(id=ex_id, **data)
            for ex_id, data in self.datasets[dataset_name].items()
        ]

    def create_examples(
        self, *, dataset_name: str | None = None, examples: Any = None, **kwargs: Any
    ) -> Any:
        self.calls.append(("create_examples", [e["id"] for e in examples]))
        assert dataset_name is not None
        for ex in examples:
            assert ex["id"] not in self.datasets[dataset_name], "create of existing id"
            self.datasets[dataset_name][ex["id"]] = {
                k: ex[k] for k in ("inputs", "outputs", "metadata")
            }

    def update_examples(
        self, *, dataset_name: str | None = None, updates: Any = None, **kwargs: Any
    ) -> Any:
        self.calls.append(("update_examples", [u["id"] for u in updates]))
        assert dataset_name is not None
        for up in updates:
            assert up["id"] in self.datasets[dataset_name], "update of unknown id"
            self.datasets[dataset_name][up["id"]] = {
                k: up[k] for k in ("inputs", "outputs", "metadata")
            }

    def delete_examples(self, example_ids: Sequence[Any], **kwargs: Any) -> None:
        self.calls.append(("delete_examples", list(example_ids)))
        for ds in self.datasets.values():
            for ex_id in example_ids:
                ds.pop(ex_id, None)

    def read_dataset_version(
        self, *, dataset_name: str | None = None, tag: str | None = None, **kwargs: Any
    ) -> Any:
        self.calls.append(("read_dataset_version", tag))
        tags = [LATEST_VERSION_TAG] + [name for _, _, name in self.tags]
        return SimpleNamespace(as_of=AS_OF, tags=tags)

    def update_dataset_tag(
        self, *, dataset_name: str | None = None, as_of: Any, tag: str
    ) -> None:
        self.calls.append(("update_dataset_tag", tag))
        self.tags.append((str(dataset_name), as_of, tag))


def make_entry(
    entry_id: str, question: str = "What is the dataset size?", section: str = "Data"
) -> GoldenEntry:
    return GoldenEntry(
        id=entry_id,
        question=question,
        type=QuestionType.FACTUAL,
        relevant=[Label(paper_id="p1", section=section, grade=2)],
        source_chunks=["p1:3"],
    )


ENTRIES = [make_entry("q01"), make_entry("q02", "How was it trained?", "Methods")]
SHA = "a" * 64
GIT = "abc1234"


# --- example shape ---------------------------------------------------------------


def test_example_ids_are_stable_and_distinct() -> None:
    assert example_id("q01") == example_id("q01")
    assert example_id("q01") != example_id("q02")
    assert example_id("q01") == uuid.uuid5(ls_sync.GOLDEN_NAMESPACE, "q01")


def test_entry_to_example_has_inputs_outputs_and_no_source_chunks() -> None:
    ex = entry_to_example(ENTRIES[0], SHA)
    assert ex["id"] == example_id("q01")
    assert ex["inputs"] == {"id": "q01", "question": "What is the dataset size?"}
    assert ex["outputs"] == {
        "type": "factual",
        "relevant": [{"paper_id": "p1", "section": "Data", "grade": 2}],
    }
    assert ex["metadata"] == {HASH_METADATA_KEY: SHA}


# --- sync ------------------------------------------------------------------------


def test_first_sync_creates_dataset_examples_and_tag() -> None:
    client = FakeLangSmith()
    result = sync_golden(client, ENTRIES, SHA, GIT)

    assert not result.unchanged
    assert result.dataset_created
    assert (result.created, result.updated, result.deleted) == (2, 0, 0)
    assert result.tag == GIT
    assert set(client.datasets[DATASET_NAME]) == {example_id("q01"), example_id("q02")}
    assert client.tags == [(DATASET_NAME, AS_OF, GIT)]
    assert client.calls.index(("create_dataset", DATASET_NAME)) < client.calls.index(
        ("update_dataset_tag", GIT)
    )


def test_matching_hash_is_a_noop_with_no_writes() -> None:
    client = FakeLangSmith()
    sync_golden(client, ENTRIES, SHA, GIT)
    client.calls.clear()

    result = sync_golden(client, ENTRIES, SHA, "def5678")

    assert result.unchanged
    assert client.writes == []
    assert client.tags == [(DATASET_NAME, AS_OF, GIT)]  # no new tag either


def test_change_upserts_deletes_removed_stores_hash_and_tags() -> None:
    client = FakeLangSmith()
    sync_golden(client, ENTRIES, SHA, GIT)
    client.calls.clear()

    new_entries = [
        make_entry("q02", "How was the model trained?", "Methods"),  # edited
        make_entry("q03", "Which metrics were used?", "Results"),  # added
    ]  # q01 removed
    new_sha = "b" * 64
    result = sync_golden(client, new_entries, new_sha, "def5678")

    assert (result.created, result.updated, result.deleted) == (1, 1, 1)
    assert not result.dataset_created
    assert client.writes == [
        "create_examples",
        "update_examples",
        "delete_examples",
        "update_dataset_tag",
    ]
    data = client.datasets[DATASET_NAME]
    assert set(data) == {example_id("q02"), example_id("q03")}  # q01 deleted
    assert data[example_id("q02")]["inputs"]["question"] == "How was the model trained?"
    assert all(d["metadata"] == {HASH_METADATA_KEY: new_sha} for d in data.values())
    assert client.tags[-1] == (DATASET_NAME, AS_OF, "def5678")


def test_partial_earlier_sync_is_repaired() -> None:
    """An example with a stale hash (interrupted sync) triggers a full re-sync."""
    client = FakeLangSmith()
    sync_golden(client, ENTRIES, SHA, GIT)
    client.datasets[DATASET_NAME][example_id("q02")]["metadata"] = {
        HASH_METADATA_KEY: "old"
    }

    result = sync_golden(client, ENTRIES, SHA, GIT)

    assert not result.unchanged
    assert (result.created, result.updated, result.deleted) == (0, 2, 0)


def test_retry_after_failed_tag_repairs_the_tag() -> None:
    """Examples written, tagging failed: the next sync adds the tag and nothing else."""
    client = FakeLangSmith()
    real_tag = client.update_dataset_tag

    def failing_tag(**kwargs: Any) -> None:
        raise RuntimeError("tagging failed")

    client.update_dataset_tag = failing_tag  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        sync_golden(client, ENTRIES, SHA, GIT)
    assert client.tags == []
    client.update_dataset_tag = real_tag  # type: ignore[method-assign]
    client.calls.clear()

    result = sync_golden(client, ENTRIES, SHA, GIT)

    assert not result.unchanged
    assert result.tag == GIT
    assert (result.created, result.updated, result.deleted) == (0, 0, 0)
    assert client.writes == ["update_dataset_tag"]
    assert client.tags[-1] == (DATASET_NAME, AS_OF, GIT)
    assert sync_golden(client, ENTRIES, SHA, GIT).unchanged


def test_empty_entries_refused() -> None:
    with pytest.raises(SyncError):
        sync_golden(FakeLangSmith(), [], SHA, GIT)


# --- git guard -------------------------------------------------------------------


def fake_git(*, tracked: bool = True, status: str = "", short: str = GIT) -> Any:
    calls: list[list[str]] = []

    def run(args: Sequence[str]) -> str:
        calls.append(list(args))
        if args[0] == "ls-files":
            return "data/eval/golden.jsonl\n" if tracked else ""
        if args[0] == "status":
            return status
        if args[0] == "rev-parse":
            return short + "\n"
        raise AssertionError(f"unexpected git call {args}")

    run.calls = calls  # type: ignore[attr-defined]
    return run


@pytest.fixture
def golden_file(tmp_path: Path) -> Path:
    path = tmp_path / "golden.jsonl"
    path.write_text(
        "\n".join(e.model_dump_json() for e in ENTRIES) + "\n", encoding="utf-8"
    )
    return path


def test_clean_tracked_file_passes(golden_file: Path) -> None:
    ensure_golden_committed(golden_file, fake_git())


def test_dirty_file_is_refused(golden_file: Path) -> None:
    with pytest.raises(GoldenNotCommittedError, match="uncommitted"):
        ensure_golden_committed(golden_file, fake_git(status=" M golden.jsonl\n"))


def test_untracked_file_is_refused(golden_file: Path) -> None:
    with pytest.raises(GoldenNotCommittedError, match="not tracked"):
        ensure_golden_committed(golden_file, fake_git(tracked=False))


def test_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(GoldenNotCommittedError, match="does not exist"):
        ensure_golden_committed(tmp_path / "nope.jsonl", fake_git())


def test_git_short_hash() -> None:
    assert git_short_hash(fake_git(short="1a2b3c4")) == "1a2b3c4"
    with pytest.raises(SyncError):
        git_short_hash(fake_git(short=""))


def test_prepare_golden_reports_violations(golden_file: Path, tmp_path: Path) -> None:
    papers = tmp_path / "papers"
    papers.mkdir()
    (papers / "p1.json").write_text(json.dumps({"title": "T"}), encoding="utf-8")
    # Two entries only: quotas and coverage are violated.
    with pytest.raises(GoldenInvalidError) as excinfo:
        prepare_golden(golden_file, papers)
    assert any("quota" in v for v in excinfo.value.violations)


def test_prepare_golden_rejects_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "golden.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(SyncError, match="no entries"):
        prepare_golden(empty, tmp_path)


# --- script main -----------------------------------------------------------------


def run_main(golden: Path, client: FakeLangSmith, git: Any, *extra: str) -> int:
    return sync_script.main(
        ["--golden", str(golden), *extra],
        client_factory=lambda: client,
        git=git,
        load_env=lambda: None,
    )


def test_main_missing_api_key_exits_1(
    golden_file: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    client = FakeLangSmith()

    assert run_main(golden_file, client, fake_git()) == 1

    assert "LANGSMITH_API_KEY" in caplog.text
    assert client.calls == []


def test_main_dirty_golden_exits_1(
    golden_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key-not-real")
    client = FakeLangSmith()

    assert run_main(golden_file, client, fake_git(status=" M x\n")) == 1
    assert client.calls == []


def test_main_syncs_and_second_run_is_noop(
    golden_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key-not-real")
    # The two-entry fixture is not a full valid golden set; skip rule validation here
    # (validation itself is covered above) but keep the real file hash.
    monkeypatch.setattr(
        sync_script,
        "prepare_golden",
        lambda path, papers: (ENTRIES, golden_sha256(path)),
    )
    client = FakeLangSmith()

    assert run_main(golden_file, client, fake_git()) == 0
    assert client.tags == [(DATASET_NAME, AS_OF, GIT)]

    client.calls.clear()
    assert run_main(golden_file, client, fake_git()) == 0
    assert client.writes == []


def test_main_langsmith_error_exits_1(
    golden_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key-not-real")
    monkeypatch.setattr(
        sync_script, "prepare_golden", lambda path, papers: (ENTRIES, SHA)
    )

    class Broken(FakeLangSmith):
        def has_dataset(self, **kwargs: Any) -> bool:
            raise ConnectionError("boom")

    assert run_main(golden_file, Broken(), fake_git()) == 1


# --- the real langsmith.Client has what we call ------------------------------------

USED_CLIENT_METHODS = [
    "has_dataset",
    "create_dataset",
    "list_examples",
    "create_examples",
    "update_examples",
    "delete_examples",
    "read_dataset_version",
    "update_dataset_tag",
]


def test_protocol_and_fake_methods_exist_on_real_client() -> None:
    """Names and key parameters checked against installed langsmith; no network."""
    import inspect

    from langsmith import Client

    protocol_methods = {
        name
        for name, member in vars(ls_sync.LangSmithClient).items()
        if callable(member) and not name.startswith("_")
    }
    assert protocol_methods == set(USED_CLIENT_METHODS)
    for name in USED_CLIENT_METHODS:
        assert hasattr(Client, name), f"langsmith.Client has no {name}"
        assert callable(getattr(FakeLangSmith, name))

    def params(name: str) -> set[str]:
        return set(inspect.signature(getattr(Client, name)).parameters)

    assert {"dataset_name", "description"} <= params("create_dataset")
    assert {"dataset_name", "examples"} <= params("create_examples")
    assert {"dataset_name", "updates"} <= params("update_examples")
    assert "dataset_name" in params("list_examples")
    assert {"dataset_name", "tag"} <= params("read_dataset_version")
    assert {"dataset_name", "as_of", "tag"} <= params("update_dataset_tag")
    assert "example_ids" in params("delete_examples")


# --- upload of a judged run: fakes -------------------------------------------------

SCORE_KEYS = (
    "faithful",
    "citations_correct",
    "relevant",
    "says_not_covered",
    "answer_passes",
)
OCC_RUN = "occ_occ-rag-0.6b"
FAKE_KEY = "test-key-not-real"


class FakeUploadClient(FakeLangSmith):
    """The sync fake plus `flush`, where a background upload error surfaces."""

    def __init__(self) -> None:
        super().__init__()
        self.flushed = 0
        self.upload_error: Exception | None = None
        self.on_upload_error: Callable[[Exception], None] | None = None

    def flush(self) -> None:
        self.flushed += 1
        if self.upload_error is not None:
            assert self.on_upload_error is not None
            self.on_upload_error(self.upload_error)


class FakeAevaluate:
    """Like `langsmith.aevaluate`: runs the target and the evaluators over the dataset's
    examples and swallows their errors."""

    def __init__(
        self,
        *,
        error: Exception | None = None,
        limit: int | None = None,
        change_inputs: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        change_outputs: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.error = error
        self.limit = limit
        self.change_inputs = change_inputs
        self.change_outputs = change_outputs
        self.calls: list[dict[str, Any]] = []
        self.rows: list[dict[str, Any]] = []

    async def __call__(
        self,
        target: Any,
        *,
        data: str,
        evaluators: Sequence[Any],
        client: Any,
        **kwargs: Any,
    ) -> None:
        self.calls.append({"data": data, "client": client, **kwargs})
        if self.error is not None:
            raise self.error
        for example in client.list_examples(dataset_name=data)[: self.limit]:
            inputs = dict(example.inputs)
            if self.change_inputs is not None:
                inputs = self.change_inputs(inputs)
            try:
                outputs = await target(inputs)
            except Exception:
                outputs = {}
            if self.change_outputs is not None:
                outputs = self.change_outputs(outputs)
            feedback: dict[str, float] = {}
            for evaluator in evaluators:
                try:
                    result = evaluator(inputs=inputs, outputs=outputs)
                except Exception:
                    continue
                feedback[result["key"]] = result["score"]
            self.rows.append(
                {"inputs": inputs, "outputs": outputs, "feedback": feedback}
            )


class UploadFakes:
    """Injected upload services; counts how often a client was created."""

    def __init__(self, *, aevaluate: FakeAevaluate | None = None) -> None:
        self.client = FakeUploadClient()
        self.aevaluate = aevaluate or FakeAevaluate()
        self.clients_created = 0
        self.git = fake_git()

    def services(self) -> UploadServices:
        def client_factory(
            on_upload_error: Callable[[Exception], None],
        ) -> FakeUploadClient:
            self.clients_created += 1
            self.client.on_upload_error = on_upload_error
            return self.client

        return UploadServices(
            client_factory=client_factory,
            aevaluate_factory=lambda: self.aevaluate,
            git=self.git,
        )

    def assert_nothing_uploaded(self) -> None:
        assert self.clients_created == 0
        assert self.client.calls == []
        assert self.aevaluate.calls == []


def verdict(
    *, faithful: bool, citations: bool, relevant: bool, not_covered: bool
) -> JudgeVerdict:
    return JudgeVerdict(
        faithful=faithful,
        citations_correct=citations,
        relevant=relevant,
        says_not_covered=not_covered,
        unsupported_claims=["CLAIM-MARKER"],
        reason="REASON-MARKER",
    )


UPLOAD_ENTRIES = [
    make_entry("q001", "How large is the training set?"),
    GoldenEntry(
        id="q002",
        question="What is the boiling point of water?",
        type=QuestionType.OFF_CORPUS,
        relevant=[],
        source_chunks=[],
    ),
    make_entry("q003", "Which metric is reported?", "Results"),
]
ANSWERS = {
    "q001": "It has ten thousand images [1].",
    "q002": "The provided papers do not cover this question.",
    "q003": "The paper reports nothing of the kind [1].",
}
VERDICTS = {
    "q001": verdict(faithful=True, citations=True, relevant=True, not_covered=False),
    "q002": verdict(faithful=True, citations=False, relevant=False, not_covered=True),
    "q003": verdict(faithful=False, citations=True, relevant=False, not_covered=False),
}
EXPECTED_SCORES = {
    "q001": dict(zip(SCORE_KEYS, (1.0, 1.0, 1.0, 0.0, 1.0), strict=True)),
    "q002": dict(zip(SCORE_KEYS, (1.0, 0.0, 0.0, 1.0, 1.0), strict=True)),
    "q003": dict(zip(SCORE_KEYS, (0.0, 1.0, 0.0, 0.0, 0.0), strict=True)),
}


class JudgedRun:
    """A small golden file, a generation run on it and its judgement file, in `root`."""

    name = "run_a"

    def __init__(self, root: Path) -> None:
        self.golden = root / "golden.jsonl"
        self.golden.write_text(
            "".join(e.model_dump_json() + "\n" for e in UPLOAD_ENTRIES),
            encoding="utf-8",
            newline="\n",
        )
        self.gen_runs = root / "gen_runs"
        self.judgements = root / "judgements"
        self.run = GenRun(
            meta={
                "name": self.name,
                "created_utc": "2026-01-01T00:00:00Z",
                "generator": {
                    "provider": "ollama",
                    "model": "tiny",
                    "seed": 0,
                    "unlisted": "GENERATOR-MARKER",
                },
                "prompt": {"name": "v2", "sha256": "c" * 64},
                "retrieval": {
                    "run": "rerank_minilm",
                    "golden_sha256": golden_sha256(self.golden),
                    "collection": "papers",
                    "top_k": 5,
                    "score_kind": "rerank",
                },
                "question_count": 3,
                "unlisted": "META-MARKER",
            },
            questions=tuple(
                AnswerRecord(
                    id=e.id,
                    type=e.type,
                    evidence=(("p1", 3),),
                    answer=ANSWERS[e.id],
                    first_token_ms=1.0,
                    total_ms=2.0,
                    citation_check={"status": "ok"},
                )
                for e in UPLOAD_ENTRIES
            ),
        )
        config = judge_config_sha256(DEFAULT_JUDGE_MODEL)
        self.records = {
            qid: JudgementRecord(
                id=qid,
                answer_sha256=answer_sha256(answer),
                config_sha256=config,
                verdict=VERDICTS[qid],
            )
            for qid, answer in ANSWERS.items()
        }
        self.save()

    @property
    def run_file(self) -> Path:
        return self.gen_runs / f"{self.name}.json"

    @property
    def judgement_file(self) -> Path:
        return judgements_path(self.judgements, self.name, DEFAULT_JUDGE_MODEL)

    def save(self) -> None:
        save_gen_run(self.run, self.run_file)
        save_judgements(
            Judgements({"run": self.name}, self.records), self.judgement_file
        )

    def argv(self) -> list[str]:
        return [
            "upload",
            "--run",
            self.name,
            "--golden",
            str(self.golden),
            "--gen-runs-dir",
            str(self.gen_runs),
            "--judgements-dir",
            str(self.judgements),
        ]


@pytest.fixture
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", FAKE_KEY)


@pytest.fixture
def judged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> JudgedRun:
    # Three entries are not a full golden set: skip the rule validation here (covered
    # above and by the committed-run test), keep the real file and its hash.
    monkeypatch.setattr(
        ls_sync,
        "prepare_golden",
        lambda path, papers: (load_golden(path), golden_sha256(path)),
    )
    return JudgedRun(tmp_path)


def run_upload(argv: list[str], fakes: UploadFakes, **services: Any) -> int:
    return gen_script.main(
        argv, upload_services=fakes.services(), load_env=lambda: None, **services
    )


# --- upload of a judged run: the scenarios -----------------------------------------


def test_upload_of_the_committed_occ_run_sends_stored_answers_and_verdicts(
    api_key: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """S4.3 on the committed files: one experiment, 65 rows, no judge or generator."""

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("upload must not build a judge, generator or Qdrant")

    for client_class in (GeminiClient, OllamaClient, AsyncQdrantClient):
        monkeypatch.setattr(client_class, "__init__", forbidden)
    fakes = UploadFakes()

    code = run_upload(
        ["upload", "--run", OCC_RUN],
        fakes,
        services=GenerationServices(
            client_factory=forbidden, generator_factory=forbidden
        ),
        judge_services=JudgeServices(client_factory=forbidden, judge_factory=forbidden),
    )

    assert code == 0
    run = load_gen_run(DEFAULT_GEN_RUNS_DIR / f"{OCC_RUN}.json")
    judgements = load_judgements(
        judgements_path(DEFAULT_JUDGEMENTS_DIR, OCC_RUN, DEFAULT_JUDGE_MODEL)
    )
    golden = {e.id: e for e in load_golden(DEFAULT_GOLDEN)}
    assert len(fakes.aevaluate.calls) == 1
    rows = {row["inputs"]["id"]: row for row in fakes.aevaluate.rows}
    assert len(fakes.aevaluate.rows) == len(rows) == 65
    for record in run.questions:
        row = rows[record.id]
        assert row["inputs"]["question"] == golden[record.id].question
        assert row["outputs"] == {"answer": record.answer}
        stored = judgements.records[record.id].verdict
        assert stored is not None
        assert set(row["feedback"]) == set(SCORE_KEYS)
        for key in SCORE_KEYS[:-1]:
            assert row["feedback"][key] == float(getattr(stored, key))
    # The golden set was synced first, with its hash on every example.
    examples = fakes.client.datasets[DATASET_NAME]
    sha = golden_sha256(DEFAULT_GOLDEN)
    assert len(examples) == 65
    assert all(ex["metadata"] == {HASH_METADATA_KEY: sha} for ex in examples.values())
    assert fakes.client.tags == [(DATASET_NAME, AS_OF, GIT)]
    call = fakes.aevaluate.calls[0]
    assert call["data"] == DATASET_NAME
    assert call["client"] is fakes.client
    assert call["metadata"]["run_name"] == OCC_RUN
    assert call["metadata"]["golden_sha256"] == sha
    assert "65 stored answers" in capsys.readouterr().out


@pytest.mark.parametrize("value", [None, "", "   "])
def test_upload_without_a_key_exits_1_and_names_it(
    value: str | None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """S4.4: unset and empty are the same."""
    if value is None:
        monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    else:
        monkeypatch.setenv("LANGSMITH_API_KEY", value)
    fakes = UploadFakes()

    assert run_upload(["upload", "--run", OCC_RUN], fakes) == 1

    assert "LANGSMITH_API_KEY is not set" in caplog.text
    fakes.assert_nothing_uploaded()


def test_empty_shell_value_wins_over_a_key_in_the_env_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`LANGSMITH_API_KEY=` on the command line switches the key off although `.env`
    holds one. An unset variable would be filled from `.env`."""
    env_file = tmp_path / ".env"
    env_file.write_text(f"LANGSMITH_API_KEY={FAKE_KEY}\n", encoding="utf-8")
    monkeypatch.setenv("LANGSMITH_API_KEY", "")
    fakes = UploadFakes()

    code = gen_script.main(
        ["upload", "--run", OCC_RUN],
        upload_services=fakes.services(),
        load_env=lambda: dotenv.load_dotenv(env_file),
    )

    assert code == 1
    assert "LANGSMITH_API_KEY is not set" in caplog.text
    fakes.assert_nothing_uploaded()


def test_upload_stores_verdict_scores_and_applies_the_pass_rule(
    judged: JudgedRun, api_key: None
) -> None:
    fakes = UploadFakes()

    assert run_upload(judged.argv(), fakes) == 0

    rows = {row["inputs"]["id"]: row for row in fakes.aevaluate.rows}
    assert {qid: row["feedback"] for qid, row in rows.items()} == EXPECTED_SCORES
    assert {qid: row["outputs"] for qid, row in rows.items()} == {
        qid: {"answer": answer} for qid, answer in ANSWERS.items()
    }
    assert fakes.client.flushed == 1
    call = fakes.aevaluate.calls[0]
    assert call["experiment_prefix"] == f"generation-{judged.name}"
    assert call["max_concurrency"] == 1
    assert "not human-verified" in call["description"]
    assert "not human-verified" in call["metadata"]["note"]
    assert call["metadata"]["judge_model"] == DEFAULT_JUDGE_MODEL
    assert call["metadata"]["generator"] == {
        "provider": "ollama",
        "model": "tiny",
        "seed": 0,
    }


def test_upload_sends_no_model_free_text_unlisted_field_or_key(
    judged: JudgedRun, api_key: None
) -> None:
    fakes = UploadFakes()

    assert run_upload(judged.argv(), fakes) == 0

    call = {k: v for k, v in fakes.aevaluate.calls[0].items() if k != "client"}
    sent = repr([fakes.client.datasets, call, fakes.aevaluate.rows])
    assert ANSWERS["q001"] in sent  # the check looks at the right data
    for marker in (
        "REASON-MARKER",
        "CLAIM-MARKER",
        "META-MARKER",
        "GENERATOR-MARKER",
        "p1:3",  # the golden source chunk ids
        FAKE_KEY,
    ):
        assert marker not in sent


def test_second_upload_leaves_the_dataset_untouched(
    judged: JudgedRun, api_key: None
) -> None:
    fakes = UploadFakes()
    assert run_upload(judged.argv(), fakes) == 0
    fakes.client.calls.clear()

    assert run_upload(judged.argv(), fakes) == 0

    assert fakes.client.writes == []
    assert len(fakes.aevaluate.calls) == 2


# --- upload of a judged run: refused before anything is uploaded --------------------


def _no_judgement_file(run: JudgedRun) -> None:
    run.judgement_file.unlink()


def _verdict_with_error(run: JudgedRun) -> None:
    run.records["q002"] = replace(
        run.records["q002"], verdict=None, error="judge_error: malformed"
    )
    run.save()


def _question_without_verdict(run: JudgedRun) -> None:
    del run.records["q003"]
    run.save()


def _answer_changed(run: JudgedRun) -> None:
    first, *rest = run.run.questions
    run.run = replace(
        run.run, questions=(replace(first, answer="Another answer."), *rest)
    )
    run.save()


def _other_judge_config(run: JudgedRun) -> None:
    run.records["q001"] = replace(run.records["q001"], config_sha256="0" * 64)
    run.save()


def _subset_run(run: JudgedRun) -> None:
    run.run = replace(run.run, questions=run.run.questions[:2])
    run.save()


def _unfinished_run(run: JudgedRun) -> None:
    run.run = replace(run.run, meta={**run.run.meta, "partial": True})
    run.save()


def _repeated_question(run: JudgedRun) -> None:
    run.run = replace(run.run, questions=(*run.run.questions, run.run.questions[0]))
    run.save()


def _missing_run(run: JudgedRun) -> None:
    run.run_file.unlink()


def _other_golden(run: JudgedRun) -> None:
    with run.golden.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(make_entry("q004").model_dump_json() + "\n")


@pytest.mark.parametrize(
    ("break_run", "message"),
    [
        (_no_judgement_file, "no judgement file"),
        (_verdict_with_error, "q002: judge_error: malformed"),
        (_question_without_verdict, "q003: no verdict"),
        (_answer_changed, "q001: the answer changed after it was judged"),
        (_other_judge_config, "q001: judged with another judge config"),
        (_subset_run, "is partial: no answer for 1 of 3"),
        (_unfinished_run, "unfinished (partial) run"),
        (_repeated_question, "repeats question ids"),
        (_missing_run, "generation run not found"),
        (_other_golden, "was made on golden sha256"),
    ],
)
def test_upload_refuses_a_bad_run_before_anything_is_uploaded(
    judged: JudgedRun,
    api_key: None,
    caplog: pytest.LogCaptureFixture,
    break_run: Callable[[JudgedRun], None],
    message: str,
) -> None:
    break_run(judged)
    fakes = UploadFakes()

    assert run_upload(judged.argv(), fakes) == 1

    assert message in caplog.text
    fakes.assert_nothing_uploaded()


@pytest.mark.parametrize(
    ("git", "message"),
    [
        (fake_git(status=" M golden.jsonl\n"), "uncommitted"),
        (fake_git(tracked=False), "not tracked"),
        (fake_git(short=""), "returned nothing"),
    ],
)
def test_upload_refuses_an_uncommitted_golden_file(
    judged: JudgedRun,
    api_key: None,
    caplog: pytest.LogCaptureFixture,
    git: Any,
    message: str,
) -> None:
    fakes = UploadFakes()
    fakes.git = git

    assert run_upload(judged.argv(), fakes) == 1

    assert message in caplog.text
    fakes.assert_nothing_uploaded()


def test_upload_refuses_an_invalid_golden_file(
    tmp_path: Path, api_key: None, caplog: pytest.LogCaptureFixture
) -> None:
    run = JudgedRun(tmp_path)  # real validation: three entries miss every quota
    fakes = UploadFakes()

    assert run_upload([*run.argv(), "--papers-dir", str(tmp_path)], fakes) == 1

    assert "violation" in caplog.text
    fakes.assert_nothing_uploaded()


def test_prepare_committed_golden_returns_entries_hash_and_commit(
    judged: JudgedRun,
) -> None:
    prepared = prepare_committed_golden(judged.golden, judged.golden.parent, fake_git())

    assert [e.id for e in prepared.entries] == ["q001", "q002", "q003"]
    assert prepared.sha256 == golden_sha256(judged.golden)
    assert prepared.git_hash == GIT


# --- upload of a judged run: failures during the upload exit 1 ---------------------


def _stale_question(inputs: dict[str, Any]) -> dict[str, Any]:
    return {**inputs, "question": "An older wording?"}


def _unknown_example(inputs: dict[str, Any]) -> dict[str, Any]:
    return {**inputs, "id": "q999"}


@pytest.mark.parametrize(
    ("aevaluate", "message"),
    [
        (FakeAevaluate(error=ConnectionError("boom")), "experiment: ConnectionError"),
        (
            FakeAevaluate(change_inputs=_stale_question),
            "differs from the local golden file",
        ),
        (
            FakeAevaluate(change_inputs=_unknown_example),
            "'q999' is not in the local golden file",
        ),
        (
            FakeAevaluate(change_outputs=lambda outputs: {"answer": "Other."}),
            "the outputs are not the judged answer",
        ),
        (FakeAevaluate(limit=2), "q003: no experiment score"),
    ],
    ids=["aevaluate", "stale-question", "unknown-example", "outputs", "missing-row"],
)
def test_upload_experiment_errors_exit_1(
    judged: JudgedRun,
    api_key: None,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    aevaluate: FakeAevaluate,
    message: str,
) -> None:
    fakes = UploadFakes(aevaluate=aevaluate)

    assert run_upload(judged.argv(), fakes) == 1

    assert message in caplog.text
    assert "experiment finished" not in capsys.readouterr().out


def test_upload_background_error_exits_1(
    judged: JudgedRun, api_key: None, caplog: pytest.LogCaptureFixture
) -> None:
    """The client only reports a failed background upload through its callback."""
    fakes = UploadFakes()
    fakes.client.upload_error = ConnectionError("ingest failed")

    assert run_upload(judged.argv(), fakes) == 1

    assert "background upload: ConnectionError: ingest failed" in caplog.text


def test_upload_sync_error_exits_1_without_an_experiment(
    judged: JudgedRun, api_key: None, caplog: pytest.LogCaptureFixture
) -> None:
    fakes = UploadFakes()

    def broken(**kwargs: Any) -> bool:
        raise ConnectionError("sync down")

    fakes.client.has_dataset = broken  # type: ignore[method-assign]

    assert run_upload(judged.argv(), fakes) == 1

    assert "sync down" in caplog.text
    assert fakes.aevaluate.calls == []


# --- upload of a judged run: the real langsmith package ----------------------------


def test_real_langsmith_accepts_the_upload_calls() -> None:
    """Signatures checked against installed langsmith; nothing is sent."""
    import inspect

    from langsmith import Client, aevaluate
    from langsmith.evaluation.evaluator import DynamicRunEvaluator

    assert {
        "data",
        "evaluators",
        "metadata",
        "experiment_prefix",
        "description",
        "max_concurrency",
        "client",
    } <= set(inspect.signature(aevaluate).parameters)
    assert "tracing_error_callback" in inspect.signature(Client).parameters
    assert callable(Client.flush)

    rows = {"q001": StoredRow("Q?", "A.", dict.fromkeys(SCORE_KEYS, 1.0))}
    book = ScoreBook()
    assert upload_score_keys() == SCORE_KEYS
    assert inspect.iscoroutinefunction(make_stored_answer_target(rows, book))
    evaluators = make_stored_verdict_evaluators(rows, book)
    assert len([DynamicRunEvaluator(e) for e in evaluators]) == len(SCORE_KEYS)


def test_default_upload_services_wire_the_real_langsmith(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import langsmith

    created: list[dict[str, Any]] = []
    monkeypatch.setattr(
        langsmith, "Client", lambda **kwargs: created.append(kwargs) or "client"
    )

    def on_error(exc: Exception) -> None:
        pass

    services = gen_script._upload_services()
    assert created == []  # nothing is created until the upload asks for it
    assert services.client_factory(on_error) == "client"
    assert created == [{"tracing_error_callback": on_error}]
    assert services.aevaluate_factory() is langsmith.aevaluate
    assert services.git is sync_script.run_git
