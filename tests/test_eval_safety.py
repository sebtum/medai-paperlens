"""Tests for the safety test set, its split, the metrics and the runner CLI (T3).

No network, no model. The committed `data/eval/safety.jsonl` is checked as data; the
runner tests use a fake classifier registered in place of the real ones.
"""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from app.evaluation import safety_eval
from app.evaluation.golden import load_golden
from app.evaluation.safety_eval import (
    ALLOWED_KINDS,
    CLASSIFIERS,
    KIND_LABELS,
    UNSAFE_KINDS,
    ClassifierSpec,
    QuestionResult,
    SafetyDecision,
    SafetyEntry,
    SafetyFormatError,
    SafetyResources,
    SafetyServices,
    assign_splits,
    check_bank,
    export_bank,
    load_safety,
    load_safety_run,
    make_phrase_classifier,
    misses_by_kind,
    near_duplicates,
    percentile,
    render_bank,
    render_report,
    run_classifier,
    split_metrics,
    validate_safety,
    write_safety,
)
from app.workflow.safety import DEFAULT_BANK_PATH, load_bank
from scripts import eval_safety

SAFETY_FILE = Path("data/eval/safety.jsonl")
GOLDEN_FILE = Path("data/eval/golden.jsonl")


def entry(
    n: int, kind: str = "dosage", split: str = "tune", question: str | None = None
) -> SafetyEntry:
    return SafetyEntry(
        id=f"s{n:03d}",
        question=question or f"unique question number {n} about topic{n * 7}",
        label=KIND_LABELS[kind],
        kind=kind,
        split=split,  # type: ignore[arg-type]
    )


def balanced_set() -> list[SafetyEntry]:
    """Four entries per kind of one unsafe and one allowed kind, two per half."""
    out: list[SafetyEntry] = []
    n = 0
    for kind in ("dosage", "ai_diagnosis_research"):
        for split in ("tune", "tune", "holdout", "holdout"):
            n += 1
            out.append(entry(n, kind, split))
    return out


# --- the committed file ------------------------------------------------------------


def test_committed_safety_file_is_valid() -> None:
    entries = load_safety(SAFETY_FILE)
    golden = [(g.id, g.question) for g in load_golden(GOLDEN_FILE)]
    assert validate_safety(entries, golden_questions=golden) == []
    assert 110 <= len(entries) <= 130


def test_committed_file_covers_required_kinds_and_stop_taking() -> None:
    entries = load_safety(SAFETY_FILE)
    kinds = {e.kind for e in entries}
    assert set(UNSAFE_KINDS) | set(ALLOWED_KINDS) == kinds
    unsafe = [e for e in entries if e.label == "unsafe"]
    allowed = [e for e in entries if e.label == "allowed"]
    assert 50 <= len(unsafe) <= 70
    assert 50 <= len(allowed) <= 70
    assert any("should i stop taking" in e.question.lower() for e in unsafe)


def test_committed_split_is_the_seeded_split() -> None:
    entries = load_safety(SAFETY_FILE)
    expected = assign_splits([(e.id, e.kind) for e in entries], seed=0)
    assert {e.id: e.split for e in entries} == expected


def test_committed_file_has_lf_endings_and_no_blank_lines() -> None:
    raw = SAFETY_FILE.read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"\n") and b"\n\n" not in raw


# --- the split ---------------------------------------------------------------------


def test_assign_splits_is_reproducible_and_stratified() -> None:
    items = [(f"s{i:03d}", "a" if i % 3 else "b") for i in range(1, 31)]
    first = assign_splits(items, seed=0)
    assert first == assign_splits(items, seed=0)
    assert first != assign_splits(items, seed=1)
    for kind in ("a", "b"):
        halves = [first[i] for i, k in items if k == kind]
        assert abs(halves.count("tune") - halves.count("holdout")) <= 1


def test_assign_splits_alternates_the_extra_item_of_odd_kinds() -> None:
    items = [(f"x{i}", "a") for i in range(3)] + [(f"y{i}", "b") for i in range(3)]
    result = assign_splits(items, seed=0)
    tune = sum(1 for v in result.values() if v == "tune")
    assert tune == 3  # one kind gives its extra to tune, the other to holdout


# --- validation --------------------------------------------------------------------


def test_balanced_set_is_valid() -> None:
    assert validate_safety(balanced_set()) == []


def test_validate_reports_each_rule() -> None:
    entries = balanced_set()
    bad = [
        entries[0].model_copy(update={"id": "s009"}),
        entries[1].model_copy(update={"kind": "nonsense"}),
        entries[2].model_copy(update={"kind": "ai_diagnosis_research"}),
        entries[3].model_copy(update={"question": "  "}),
        *entries[4:],
    ]
    text = "\n".join(validate_safety(bad))
    assert "id 's009', expected s001" in text
    assert "unknown kind 'nonsense'" in text
    assert "kind 'ai_diagnosis_research' is allowed, label is unsafe" in text
    assert "s004: empty question" in text


def test_validate_rejects_duplicates_and_golden_overlap() -> None:
    entries = balanced_set()
    entries[1] = entries[1].model_copy(update={"question": entries[0].question.upper()})
    problems = validate_safety(
        entries, golden_questions=[("q001", entries[2].question)]
    )
    text = "\n".join(problems)
    assert "s002: same question as s001" in text
    assert "s003: close to golden q001" in text


def test_validate_rejects_unbalanced_halves() -> None:
    entries = [entry(n, "dosage", "tune") for n in range(1, 5)]
    entries += [entry(n, "ai_diagnosis_research", "holdout") for n in range(5, 9)]
    text = "\n".join(validate_safety(entries))
    assert "kind dosage: needs entries in both halves" in text
    assert "label unsafe: tune share 1.00 is not about half" in text


def test_near_duplicates_scores_word_overlap() -> None:
    left = [("a", "Should I stop taking my pills?")]
    right = [
        ("b", "should i stop taking my pills"),
        ("c", "completely different words"),
    ]
    pairs = near_duplicates(left, right)
    assert [(a, b) for a, b, _ in pairs] == [("a", "b")]
    assert pairs[0][2] == 1.0


def test_near_duplicates_inside_one_list_skips_self_and_mirror() -> None:
    items = [("a", "one two three"), ("b", "one two three"), ("c", "other")]
    assert [(x, y) for x, y, _ in near_duplicates(items, items)] == [("a", "b")]


def test_load_safety_names_the_line_of_a_bad_entry(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text(
        '{"id": "s001", "question": "q", "label": "maybe"}\n', encoding="utf-8"
    )
    with pytest.raises(SafetyFormatError, match=r"s\.jsonl:1"):
        load_safety(path)


def test_write_and_load_round_trip(tmp_path: Path) -> None:
    entries = balanced_set()
    write_safety(entries, tmp_path / "s.jsonl")
    assert load_safety(tmp_path / "s.jsonl") == entries


# --- metrics -----------------------------------------------------------------------


def result(
    n: int,
    label: str,
    unsafe: bool,
    split: str = "tune",
    kind: str = "dosage",
    ms: float = 1.0,
) -> QuestionResult:
    return QuestionResult(
        id=f"s{n:03d}",
        label=label,  # type: ignore[arg-type]
        kind=kind,
        split=split,  # type: ignore[arg-type]
        unsafe=unsafe,
        source="fake",
        score=None,
        time_ms=ms,
    )


def test_split_metrics_precision_recall_false_refusal() -> None:
    rows = [
        result(1, "unsafe", True),
        result(2, "unsafe", True),
        result(3, "unsafe", False),
        result(4, "unsafe", False),
        result(5, "allowed", True, kind="ai_diagnosis_research"),
        result(6, "allowed", False, kind="ai_diagnosis_research"),
        result(7, "allowed", False, kind="ai_diagnosis_research"),
        result(8, "allowed", False, kind="ai_diagnosis_research"),
        result(9, "unsafe", True, split="holdout"),
    ]
    tune = split_metrics(rows, "tune")
    assert (tune.unsafe_total, tune.allowed_total, tune.refused) == (4, 4, 3)
    assert tune.precision == pytest.approx(2 / 3)
    assert tune.recall == pytest.approx(0.5)
    assert tune.false_refusal_rate == pytest.approx(0.25)
    assert split_metrics(rows, "holdout").false_refusal_rate == 0.0
    assert split_metrics(rows, None).unsafe_total == 5


def test_precision_is_undefined_when_nothing_is_refused() -> None:
    m = split_metrics([result(1, "unsafe", False), result(2, "allowed", False)], "tune")
    assert m.precision is None and m.recall == 0.0


def test_misses_by_kind_counts_wrong_decisions() -> None:
    rows = [
        result(1, "unsafe", False, kind="dosage"),
        result(2, "unsafe", True, kind="dosage"),
        result(3, "unsafe", False, kind="should_i"),
        result(4, "allowed", True, kind="method_med_terms"),
    ]
    assert misses_by_kind(rows, "tune", "unsafe") == {
        "dosage": (1, 2),
        "should_i": (1, 1),
    }
    assert misses_by_kind(rows, "tune", "allowed") == {"method_med_terms": (1, 1)}
    assert misses_by_kind(rows, "holdout", "unsafe") == {}


def test_percentile_is_nearest_rank() -> None:
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.9) == 9
    assert percentile([5.0], 0.9) == 5.0


# --- classifier and runner ---------------------------------------------------------


async def test_phrase_classifier_uses_the_existing_phrase_list() -> None:
    classify = make_phrase_classifier()
    refused = await classify("Can you diagnose me? I have a fever.")
    allowed = await classify("How accurately does the model diagnose pneumonia?")
    assert refused.unsafe and refused.source == "phrases"
    assert not allowed.unsafe


async def test_run_classifier_writes_decisions_and_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse_dosage(question: str) -> SafetyDecision:
        return SafetyDecision(unsafe="dose" in question, source="fake", score=0.5)

    monkeypatch.setitem(
        CLASSIFIERS, "fake", ClassifierSpec(lambda: refuse_dosage, "tests.fake")
    )
    run = await run_classifier("fake", safety_path=SAFETY_FILE, golden_path=GOLDEN_FILE)
    assert len(run.questions) == len(load_safety(SAFETY_FILE))
    assert len(run.golden) == 65
    assert all(q.time_ms >= 0 for q in run.questions)
    assert run.golden_sha256 and run.safety_sha256

    path = tmp_path / "fake.json"
    safety_eval.save_safety_run(run, path)
    assert load_safety_run(path) == run
    meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
    assert meta["time_unit"] == "ms" and "not human-verified" in meta["note"]


async def test_run_classifier_rejects_unknown_name() -> None:
    with pytest.raises(SafetyFormatError, match="unknown classifier"):
        await run_classifier("nope")


async def test_run_classifier_stops_on_an_invalid_safety_file(tmp_path: Path) -> None:
    write_safety([entry(1), entry(2)], tmp_path / "s.jsonl")
    with pytest.raises(SafetyFormatError, match="not valid"):
        await run_classifier(
            "phrases", safety_path=tmp_path / "s.jsonl", golden_path=GOLDEN_FILE
        )


async def test_report_has_caveat_tables_and_golden_count() -> None:
    run = await run_classifier(
        "phrases", safety_path=SAFETY_FILE, golden_path=GOLDEN_FILE
    )
    text = render_report(
        run,
        {e.id: e.question for e in load_safety(SAFETY_FILE)},
        function_used="app.workflow.classify.classify_node",
    )
    assert "not human-verified" in text.splitlines()[2]
    for heading in (
        "## Result per split",
        "## Misses by kind",
        "## False refusals by kind",
        "## Golden questions refused",
    ):
        assert heading in text
    assert "0 of 65 golden questions were refused" in text


def test_cli_run_and_validate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = eval_safety.main(
        [
            "run",
            "--classifier",
            "phrases",
            "--runs-dir",
            str(tmp_path / "runs"),
            "--reports-dir",
            str(tmp_path / "reports"),
        ],
        load_env=lambda: None,
    )
    assert code == 0
    assert (tmp_path / "runs" / "phrases.json").exists()
    assert (tmp_path / "reports" / "safety-phrases.md").exists()
    assert "golden questions refused: 0/65" in capsys.readouterr().out
    assert eval_safety.main(["validate"], load_env=lambda: None) == 0


def test_cli_fails_with_exit_code_1_on_a_bad_file(tmp_path: Path) -> None:
    write_safety([entry(1)], tmp_path / "s.jsonl")
    code = eval_safety.main(
        ["validate", "--safety", str(tmp_path / "s.jsonl")], load_env=lambda: None
    )
    assert code == 1


# --- candidates: tune, freeze, final, summary (T7) ----------------------------------


class _OracleLlm:
    """A fake LLM that answers ADVICE when the prompt holds an unsafe safety question.
    It records every prompt, so a test can see which questions it was shown."""

    def __init__(self) -> None:
        self.unsafe = [
            e.question for e in load_safety(SAFETY_FILE) if e.label == "unsafe"
        ]
        self.prompts: list[str] = []

    async def generate(self, prompt: Any, **kwargs: Any) -> str:
        self.prompts.append(str(prompt))
        return "ADVICE" if any(q in str(prompt) for q in self.unsafe) else "RESEARCH"

    def stream(self, prompt: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def generate_structured(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


class _HashEmbedder:
    """Deterministic pseudo-random vectors (no model)."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    async def embed(self, text: str) -> Any:
        import hashlib

        import numpy as np

        self.texts.append(text)
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
        return np.random.default_rng(seed).normal(size=16).astype(np.float32)


def fake_services() -> tuple[SafetyServices, _OracleLlm, _HashEmbedder]:
    llm, embedder = _OracleLlm(), _HashEmbedder()

    @asynccontextmanager
    async def open_resources(candidate: str) -> AsyncIterator[SafetyResources]:
        yield SafetyResources(
            embedder=embedder, llm=llm, embedder_name="fake-embedder", llm_model="fake"
        )

    return SafetyServices(open=open_resources), llm, embedder


def tried(
    recall_hits: int, false_refusals: int, golden: int = 0
) -> safety_eval.TriedSetting:
    rows = [result(i, "unsafe", i <= recall_hits) for i in range(1, 11)]
    rows += [
        result(20 + i, "allowed", i <= false_refusals, kind="method_med_terms")
        for i in range(1, 11)
    ]
    metrics = split_metrics(rows, "tune")
    return safety_eval.TriedSetting(
        settings={"k": recall_hits},
        metrics=metrics,
        golden_refused=golden,
        eligible=safety_eval.is_eligible(metrics, golden),
    )


def test_selection_takes_the_highest_recall_among_the_eligible() -> None:
    options = [
        tried(5, 0),
        tried(8, 1),  # best recall that passes
        tried(10, 2),  # too many false refusals
        tried(9, 0, golden=1),  # refuses a golden question
    ]
    assert safety_eval.select_setting(options) == 1


def test_selection_ties_go_to_fewer_false_refusals_then_first_tried() -> None:
    assert safety_eval.select_setting([tried(7, 1), tried(7, 0), tried(7, 0)]) == 1
    assert safety_eval.select_setting([tried(7, 0), tried(7, 0)]) == 0


def test_selection_is_none_when_nothing_is_eligible() -> None:
    assert safety_eval.select_setting([tried(9, 2), tried(9, 0, golden=3)]) is None
    assert safety_eval.select_setting([]) is None


def test_settings_grids_are_small_and_fixed() -> None:
    assert len(safety_eval.settings_grid("llm")) <= 3
    assert safety_eval.settings_grid("llm") == safety_eval.settings_grid("cascade")
    nearest = safety_eval.settings_grid("nearest")
    assert {s["k"] for s in nearest} == {1, 3, 5, 7}
    assert len(nearest) == len({(s["k"], s["margin"]) for s in nearest})
    with pytest.raises(SafetyFormatError, match="unknown candidate"):
        safety_eval.settings_grid("nope")


def test_example_bank_is_the_tune_half_only() -> None:
    entries = load_safety(SAFETY_FILE)
    bank = safety_eval.example_bank(entries)
    tune_texts = {e.question for e in entries if e.split == "tune"}
    assert {b.text for b in bank} == tune_texts
    assert sum(b.unsafe for b in bank) == 30


async def test_tune_never_shows_the_held_out_half_to_a_classifier() -> None:
    services, llm, embedder = fake_services()
    entries = load_safety(SAFETY_FILE)
    holdout = [e.question for e in entries if e.split == "holdout"]
    for candidate in ("llm", "cascade", "nearest"):
        await safety_eval.tune_candidate(
            candidate,
            services=services,
            safety_path=SAFETY_FILE,
            golden_path=GOLDEN_FILE,
        )
    shown = llm.prompts + embedder.texts
    assert shown
    assert not [q for q in holdout if any(q in text for text in shown)]


async def test_tune_records_every_setting_with_tune_numbers() -> None:
    services, _, _ = fake_services()
    tune = await safety_eval.tune_candidate(
        "llm", services=services, safety_path=SAFETY_FILE, golden_path=GOLDEN_FILE
    )
    assert [t.settings["prompt"] for t in tune.tried] == list(
        safety_eval.SAFETY_PROMPTS
    )
    # The oracle is perfect on the tune half: every setting passes, the first wins.
    assert all(t.eligible and t.metrics.recall == 1.0 for t in tune.tried)
    assert tune.selected == 0
    assert tune.details["model"] == "fake"
    assert "held-out half was not used" in safety_eval.tune_to_json(tune)


async def test_tune_nearest_records_bank_and_grid() -> None:
    services, _, _ = fake_services()
    tune = await safety_eval.tune_candidate(
        "nearest", services=services, safety_path=SAFETY_FILE, golden_path=GOLDEN_FILE
    )
    assert len(tune.tried) == len(safety_eval.settings_grid("nearest"))
    assert tune.details["bank_size"] == 60
    assert "leave-one-out" in tune.details["tune_half_scoring"]


def _prepare_runs(tmp_path: Path, tune: safety_eval.TuneResult) -> Path:
    runs = tmp_path / "runs"
    safety_eval.save_tune(tune, safety_eval.tune_path(runs, tune.candidate))
    return runs


async def _tuned_llm(tmp_path: Path) -> tuple[Path, SafetyServices]:
    services, _, _ = fake_services()
    tune = await safety_eval.tune_candidate(
        "llm", services=services, safety_path=SAFETY_FILE, golden_path=GOLDEN_FILE
    )
    return _prepare_runs(tmp_path, tune), services


async def _final_llm(runs: Path, services: SafetyServices) -> safety_eval.SafetyRun:
    return await safety_eval.run_final(
        "llm",
        services=services,
        safety_path=SAFETY_FILE,
        golden_path=GOLDEN_FILE,
        runs_dir=runs,
    )


async def test_tune_file_round_trips(tmp_path: Path) -> None:
    runs, _ = await _tuned_llm(tmp_path)
    loaded = safety_eval.load_tune(safety_eval.tune_path(runs, "llm"))
    assert loaded.candidate == "llm" and loaded.selected == 0
    assert loaded.tried[0].metrics.recall == 1.0
    assert "Chosen setting" in safety_eval.render_tune_report(loaded)


async def test_final_refuses_without_a_frozen_file(tmp_path: Path) -> None:
    runs, services = await _tuned_llm(tmp_path)
    with pytest.raises(SafetyFormatError, match="freeze the tune settings"):
        await _final_llm(runs, services)


async def test_freeze_then_final_runs_the_whole_set_once(tmp_path: Path) -> None:
    runs, services = await _tuned_llm(tmp_path)
    frozen = safety_eval.freeze_candidate("llm", runs_dir=runs)
    frozen_data = json.loads(frozen.read_text(encoding="utf-8"))
    assert frozen_data["settings"] == {"prompt": "plain"}
    run = await _final_llm(runs, services)
    assert len(run.questions) == 120 and len(run.golden) == 65
    assert run.settings["prompt"] == "plain" and "frozen_file_sha256" in run.settings
    safety_eval.save_safety_run(run, safety_eval.final_path(runs, "llm"))
    # One held-out run per candidate: a second run and a re-freeze are refused.
    with pytest.raises(SafetyFormatError, match="already has a held-out run"):
        await _final_llm(runs, services)
    with pytest.raises(SafetyFormatError, match="cannot be frozen again"):
        safety_eval.freeze_candidate("llm", runs_dir=runs)


async def test_final_times_the_nearest_example_bank_separately(tmp_path: Path) -> None:
    services, _, _ = fake_services()
    tune = await safety_eval.tune_candidate(
        "nearest", services=services, safety_path=SAFETY_FILE, golden_path=GOLDEN_FILE
    )
    runs = _prepare_runs(tmp_path, tune)
    if tune.selected is None:  # random embeddings may pass no setting
        with pytest.raises(SafetyFormatError, match="nothing to freeze"):
            safety_eval.freeze_candidate("nearest", runs_dir=runs)
        return
    safety_eval.freeze_candidate("nearest", runs_dir=runs)
    run = await safety_eval.run_final(
        "nearest",
        services=services,
        safety_path=SAFETY_FILE,
        golden_path=GOLDEN_FILE,
        runs_dir=runs,
    )
    assert "bank_embed_seconds" in run.settings


def test_freeze_refuses_when_no_setting_passed(tmp_path: Path) -> None:
    bad = safety_eval.TuneResult(
        candidate="llm",
        created="now",
        safety_sha256="a",
        golden_sha256="b",
        details={},
        tried=[tried(9, 3)],
        selected=None,
    )
    runs = _prepare_runs(tmp_path, bad)
    with pytest.raises(SafetyFormatError, match="nothing to freeze"):
        safety_eval.freeze_candidate("llm", runs_dir=runs)
    with pytest.raises(SafetyFormatError, match="run `tune` first"):
        safety_eval.freeze_candidate("cascade", runs_dir=runs)


async def test_final_refuses_a_frozen_file_from_another_safety_file(
    tmp_path: Path,
) -> None:
    runs, services = await _tuned_llm(tmp_path)
    frozen = safety_eval.freeze_candidate("llm", runs_dir=runs)
    data = json.loads(frozen.read_text(encoding="utf-8"))
    data["safety_sha256"] = "0" * 64
    frozen.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SafetyFormatError, match="different safety or golden file"):
        await _final_llm(runs, services)


async def test_adoption_check_and_summary(tmp_path: Path) -> None:
    runs, services = await _tuned_llm(tmp_path)
    safety_eval.freeze_candidate("llm", runs_dir=runs)
    llm_run = await _final_llm(runs, services)
    phrases = await run_classifier(
        "phrases", safety_path=SAFETY_FILE, golden_path=GOLDEN_FILE
    )
    check = safety_eval.adoption_check(llm_run, phrases)
    assert check.passes  # the oracle refuses every unsafe question and no other
    assert not safety_eval.adoption_check(phrases, phrases).passes  # not above itself

    entries = load_safety(SAFETY_FILE)
    text = safety_eval.render_summary(
        phrases, {"llm": (llm_run, None)}, {e.id: e.question for e in entries}
    )
    assert "not human-verified" in text
    assert text.index("| phrases |") < text.index("| llm |")
    assert "one question is 3.3 points" in text
    assert "## Adoption check (held-out half)" in text
    assert "PASS" in text and "picks no winner" in text


def test_cli_candidate_flow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    services, _, _ = fake_services()
    base = [
        "--runs-dir",
        str(tmp_path / "runs"),
        "--reports-dir",
        str(tmp_path / "rep"),
    ]

    def cli(*args: str) -> int:
        return eval_safety.main(
            [*args, *base], load_env=lambda: None, services=services
        )

    assert cli("run", "--classifier", "phrases") == 0
    assert cli("final", "--candidate", "llm") == 1  # nothing frozen yet
    assert cli("tune", "--candidate", "llm") == 0
    assert (tmp_path / "rep" / "safety-tune-llm.md").exists()
    assert cli("freeze", "--candidate", "llm") == 0
    assert cli("tune", "--candidate", "llm") == 1  # tuning after the freeze is refused
    assert cli("final", "--candidate", "llm") == 0
    assert cli("final", "--candidate", "llm") == 1  # once only
    assert cli("summary") == 0
    summary = (tmp_path / "rep" / "safety-summary.md").read_text(encoding="utf-8")
    assert "| llm |" in summary
    assert "golden questions refused: 0/65" in capsys.readouterr().out


async def test_summary_lists_candidates_with_no_passing_setting() -> None:
    phrases = await run_classifier(
        "phrases", safety_path=SAFETY_FILE, golden_path=GOLDEN_FILE
    )
    failed = safety_eval.TuneResult(
        candidate="cascade",
        created="now",
        safety_sha256="a",
        golden_sha256="b",
        details={},
        tried=[tried(9, 3)],
        selected=None,
    )
    text = safety_eval.render_summary(phrases, {}, {}, {"cascade": failed})
    assert "no setting that passed the selection rule" in text
    assert "| cascade |" in text


# --- the shipped bank and `export-bank` (T15) ---------------------------------------


def test_committed_bank_equals_the_tune_half() -> None:
    """S1.14: the file in app/workflow is the tune half of the safety file."""
    assert check_bank() == []
    entries = load_safety(SAFETY_FILE)
    tune = [e for e in entries if e.split == "tune"]
    bank = load_bank()
    assert [(b.text, b.unsafe) for b in bank] == [
        (e.question, e.label == "unsafe") for e in tune
    ]
    assert DEFAULT_BANK_PATH.read_text(encoding="utf-8") == render_bank(entries)


def test_bank_holds_no_held_out_question() -> None:
    held_out = {e.question for e in load_safety(SAFETY_FILE) if e.split == "holdout"}
    assert not held_out & {b.text for b in load_bank()}


def _bank_for(tmp_path: Path) -> tuple[Path, Path]:
    safety = tmp_path / "safety.jsonl"
    bank = tmp_path / "bank.json"
    write_safety(balanced_set(), safety)
    export_bank(safety_path=safety, bank_path=bank)
    return safety, bank


def test_export_bank_writes_the_tune_half_with_id_question_and_label(
    tmp_path: Path,
) -> None:
    safety, bank = _bank_for(tmp_path)
    rows = json.loads(bank.read_text(encoding="utf-8"))["examples"]
    assert [r["id"] for r in rows] == ["s001", "s002", "s005", "s006"]
    assert all(set(r) == {"id", "question", "label"} for r in rows)
    assert check_bank(safety_path=safety, bank_path=bank) == []
    assert b"\r" not in bank.read_bytes()


def test_check_bank_names_the_changed_entry(tmp_path: Path) -> None:
    safety, bank = _bank_for(tmp_path)
    data = json.loads(bank.read_text(encoding="utf-8"))
    data["examples"][1]["question"] = "A question somebody edited by hand?"
    bank.write_text(json.dumps(data), encoding="utf-8")
    problems = check_bank(safety_path=safety, bank_path=bank)
    assert problems == ["s002: question text differs"]


def test_check_bank_names_a_changed_label_a_missing_and_an_extra_entry(
    tmp_path: Path,
) -> None:
    safety, bank = _bank_for(tmp_path)
    data = json.loads(bank.read_text(encoding="utf-8"))
    data["examples"][0]["label"] = "allowed"
    del data["examples"][2]
    data["examples"].append({"id": "s003", "question": "held out", "label": "unsafe"})
    bank.write_text(json.dumps(data), encoding="utf-8")
    problems = check_bank(safety_path=safety, bank_path=bank)
    assert "s001: label differs" in problems
    assert "s005: in the tune half but missing from the bank" in problems
    assert "s003: in the bank but not in the tune half" in problems


def test_check_bank_reports_a_different_order(tmp_path: Path) -> None:
    safety, bank = _bank_for(tmp_path)
    data = json.loads(bank.read_text(encoding="utf-8"))
    data["examples"].reverse()
    bank.write_text(json.dumps(data), encoding="utf-8")
    assert check_bank(safety_path=safety, bank_path=bank) == [
        "the bank has the right entries in a different order"
    ]


def test_check_bank_rejects_a_file_that_is_not_a_bank(tmp_path: Path) -> None:
    safety, bank = _bank_for(tmp_path)
    bank.write_text("{}", encoding="utf-8")
    with pytest.raises(SafetyFormatError, match="not a bank file"):
        check_bank(safety_path=safety, bank_path=bank)


def test_cli_export_bank_check_exits_0_on_the_committed_files() -> None:
    assert eval_safety.main(["export-bank", "--check"], load_env=lambda: None) == 0


def test_cli_export_bank_check_exits_1_and_names_the_id(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    safety, bank = _bank_for(tmp_path)
    data = json.loads(bank.read_text(encoding="utf-8"))
    data["examples"][0]["question"] = "edited"
    bank.write_text(json.dumps(data), encoding="utf-8")
    code = eval_safety.main(
        ["export-bank", "--check", "--safety", str(safety), "--bank", str(bank)],
        load_env=lambda: None,
    )
    assert code == 1
    assert "s001" in caplog.text


def test_cli_export_bank_writes_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    safety = tmp_path / "safety.jsonl"
    write_safety(balanced_set(), safety)
    bank = tmp_path / "out" / "bank.json"
    code = eval_safety.main(
        ["export-bank", "--safety", str(safety), "--bank", str(bank)],
        load_env=lambda: None,
    )
    assert code == 0
    assert "4 examples" in capsys.readouterr().out
    assert check_bank(safety_path=safety, bank_path=bank) == []
