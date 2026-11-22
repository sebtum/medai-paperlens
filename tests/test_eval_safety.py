"""Tests for the safety test set, its split, the metrics and the runner CLI (T3).

No network, no model. The committed `data/eval/safety.jsonl` is checked as data; the
runner tests use a fake classifier registered in place of the real ones.
"""

import json
from pathlib import Path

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
    assign_splits,
    load_safety,
    load_safety_run,
    make_phrase_classifier,
    misses_by_kind,
    near_duplicates,
    percentile,
    render_report,
    run_classifier,
    split_metrics,
    validate_safety,
    write_safety,
)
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
