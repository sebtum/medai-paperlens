"""Tests for the agreement module (app.evaluation.agreement).

Cohen's kappa and the repeat agreement are pure functions. The calibration sample, the
blind rate sheet and the ratings import (Phase 11, T10) use fakes only: a synthetic
golden file, small generation runs and an in-memory async Qdrant. No Qdrant, Gemini or
network. The golden set is LLM-labelled (Claude), not human-verified; these tests only
check the code.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.evaluation.agreement import (
    RATING_CRITERIA,
    RateSheetOptions,
    RatingsImportError,
    SampleFormatError,
    SampleOptions,
    allocate_by_type,
    build_sample,
    cohen_kappa,
    load_sample,
    rate_import_command,
    rate_sheet_command,
    render_rate_sheet,
    repeat_agreement,
    sample_command,
)
from app.evaluation.generation import AnswerRecord, GenRun, save_gen_run
from app.evaluation.golden import QUOTAS, QuestionType, golden_sha256
from app.evaluation.judge import (
    CRITERIA,
    JUDGE_RUBRIC,
    JudgeItem,
    JudgeServices,
    load_ratings,
)
from app.evaluation.runner import RunError
from app.retrieval.ingestion import point_id


def test_perfect_agreement_gives_kappa_one() -> None:
    a = [True, False, True, False, True, False, True, True]
    result = cohen_kappa(a, list(a))
    assert result.kappa == pytest.approx(1.0)
    assert result.agreement == 1.0
    assert result.n == 8
    assert result.lo is not None and result.hi is not None
    assert result.hi == pytest.approx(1.0)


def test_known_value() -> None:
    # 2x2 table: both yes 20, both no 15, a yes / b no 5, a no / b yes 10.
    a = [True] * 20 + [False] * 15 + [True] * 5 + [False] * 10
    b = [True] * 20 + [False] * 15 + [False] * 5 + [True] * 10
    result = cohen_kappa(a, b)
    # po = 0.7, pa = 0.5, pb = 0.6, pe = 0.3 + 0.2 = 0.5, kappa = 0.4
    assert result.agreement == pytest.approx(0.7)
    assert result.kappa == pytest.approx(0.4)
    assert result.lo is not None and result.hi is not None
    assert result.lo < 0.4 < result.hi


def test_opposite_raters_give_negative_kappa() -> None:
    a = [True, False] * 5
    result = cohen_kappa(a, [not x for x in a])
    assert result.kappa == pytest.approx(-1.0)
    assert result.agreement == 0.0


def test_a_constant_rater_is_undefined_not_zero() -> None:
    result = cohen_kappa([True] * 10, [True, False] * 5)
    assert result.kappa is None
    assert result.lo is None and result.hi is None
    assert result.undefined is not None and "one rater" in result.undefined
    assert result.agreement == pytest.approx(0.5)


def test_two_constant_raters_are_undefined_too() -> None:
    result = cohen_kappa([True] * 6, [True] * 6)
    assert result.kappa is None
    assert result.agreement == 1.0
    assert result.undefined is not None and "both raters" in result.undefined


def test_no_items_is_undefined() -> None:
    result = cohen_kappa([], [])
    assert result.kappa is None and result.n == 0 and result.agreement is None


def test_unequal_lengths_are_an_error() -> None:
    with pytest.raises(ValueError, match="same items"):
        cohen_kappa([True], [True, False])


def test_the_range_is_deterministic_and_seed_dependent() -> None:
    a = [True, False, True, True, False, False, True, False, True, True] * 2
    b = [True, False, False, True, False, True, True, False, True, False] * 2
    first = cohen_kappa(a, b)
    assert cohen_kappa(a, b) == first
    assert cohen_kappa(a, b, seed=1) != first
    assert first.usable_resamples <= 1000


def test_resamples_without_two_classes_are_skipped() -> None:
    # One lone "no" in rater a: many resamples draw only "yes" and have no kappa.
    a = [True] * 11 + [False]
    b = [True] * 10 + [False, False]
    result = cohen_kappa(a, b)
    assert result.kappa is not None
    assert result.usable_resamples < 1000


def test_too_few_usable_resamples_gives_no_range() -> None:
    # Each rater has one "no": a resample needs both, which is rare.
    a = [True] * 29 + [False]
    b = [True] * 28 + [False, True]
    result = cohen_kappa(a, b)
    assert result.kappa is not None
    assert result.usable_resamples < 500
    assert result.lo is None and result.hi is None


def test_repeat_agreement_counts_identical_answers() -> None:
    result = repeat_agreement([True, False, True, True], [True, True, True, False])
    assert result.n == 4 and result.identical == 2
    assert result.share == 0.5
    assert repeat_agreement([], []).share is None
    with pytest.raises(ValueError, match="same items"):
        repeat_agreement([True], [])


# ---------------------------------------------------------------------------
# Calibration sample, blind rate sheet and ratings import (Phase 11, T10)
# ---------------------------------------------------------------------------

RUNS = ("v1_qwen3-0.6b", "v2_qwen3-0.6b", "v2_qwen3-1.7b")
CHUNK_TEXT = {
    ("alpha", 0): "ALPHA-ZERO sentinel passage about beam search width.",
    ("alpha", 1): "ALPHA-ONE sentinel passage about the training schedule.",
}


def _golden_rows() -> list[dict[str, str]]:
    rows = []
    number = 0
    for qtype, quota in QUOTAS.items():
        for _ in range(quota):
            number += 1
            rows.append(
                {
                    "id": f"q{number:03d}",
                    "question": f"Question number {number}?",
                    "type": qtype.value,
                }
            )
    return rows


class FakeQdrant:
    def __init__(self) -> None:
        self.points = [
            SimpleNamespace(
                id=point_id(p, i),
                payload={
                    "paper_id": p,
                    "chunk_index": i,
                    "section": f"Section {i}",
                    "title": f"Title of {p}",
                    "authors": ["Doe, Jane"],
                    "year": 2024,
                    "doi": "10.1000/xyz",
                    "page": i + 2,
                    "text": text,
                },
            )
            for (p, i), text in CHUNK_TEXT.items()
        ]

    async def retrieve(self, **kwargs: Any) -> list[SimpleNamespace]:
        wanted = set(kwargs["ids"])
        return [p for p in self.points if p.id in wanted]

    async def close(self) -> None:
        return None


def fake_services() -> JudgeServices:
    return JudgeServices(client_factory=FakeQdrant)  # type: ignore[arg-type]


class World:
    """A synthetic golden file and three generation runs in a temporary folder."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        tmp_path.mkdir(parents=True)
        self.golden = tmp_path / "golden.jsonl"
        rows = _golden_rows()
        self.golden.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        self.sha = golden_sha256(self.golden)
        self.gen_runs = tmp_path / "gen_runs"
        for name in RUNS:
            save_gen_run(self.run(name), self.gen_runs / f"{name}.json")
        self.sample_path = tmp_path / "sample.json"

    def run(self, name: str, suffix: str = "") -> GenRun:
        return GenRun(
            meta={
                "name": name,
                "retrieval": {
                    "run": "none",
                    "golden_sha256": self.sha,
                    "collection": "papers",
                    "top_k": 5,
                },
            },
            questions=tuple(
                AnswerRecord(
                    id=r["id"],
                    type=QuestionType(r["type"]),
                    evidence=(("alpha", 0), ("alpha", 1)),
                    answer=f"ANSWER-TEXT-{RUNS.index(name)} {r['id']} [1].{suffix}",
                    first_token_ms=1.0,
                    total_ms=2.0,
                    citation_check={"status": "ok"},
                )
                for r in _golden_rows()
            ),
        )

    def sample_options(self, **changes: Any) -> SampleOptions:
        params: dict[str, Any] = {
            "runs": RUNS,
            "out": self.sample_path,
            "golden_path": self.golden,
            "gen_runs_dir": self.gen_runs,
        }
        params.update(changes)
        return SampleOptions(**params)

    def sheet_options(self, out_dir: Path) -> RateSheetOptions:
        return RateSheetOptions(
            out_dir=out_dir,
            sample=self.sample_path,
            golden_path=self.golden,
            runs_dir=self.tmp / "retrieval_runs",
            gen_runs_dir=self.gen_runs,
        )


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path / "world")


def test_allocation_follows_the_quotas() -> None:
    counts = allocate_by_type(40)
    assert sum(counts.values()) == 40
    assert counts[QuestionType.OFF_CORPUS] == 12
    assert sum(n for t, n in counts.items() if t is not QuestionType.OFF_CORPUS) == 28
    assert counts[QuestionType.FACTUAL] == 6
    assert counts[QuestionType.CROSS_PAPER] == 5
    assert allocate_by_type(65) == dict(QUOTAS)
    with pytest.raises(RunError):
        allocate_by_type(66)


def test_sample_is_stratified_distinct_and_deterministic(world: World) -> None:
    sample = build_sample(world.sample_options())
    assert sample == build_sample(world.sample_options())
    ids = [e.id for e in sample.entries]
    assert len(ids) == len(set(ids)) == 40
    types = {r["id"]: r["type"] for r in _golden_rows()}
    by_type: dict[str, int] = {}
    for qid in ids:
        by_type[types[qid]] = by_type.get(types[qid], 0) + 1
    assert by_type == {t.value: n for t, n in allocate_by_type(40).items()}
    assert sample.meta["golden_sha256"] == world.sha
    assert sorted(sample.meta["per_run"].values()) == [13, 13, 14]
    assert {e.run for e in sample.entries} == set(RUNS)
    other = build_sample(world.sample_options(seed=1))
    assert [e.id for e in other.entries] != ids


def test_sample_file_has_no_answer_text(world: World) -> None:
    sample_command(world.sample_options())
    text = world.sample_path.read_text(encoding="utf-8")
    assert "ANSWER-TEXT" not in text
    loaded = load_sample(world.sample_path)
    assert len(loaded.entries) == 40
    assert all(len(e.answer_sha256) == 64 for e in loaded.entries)
    assert "not human-verified" in loaded.meta["note"]


def test_sample_refuses_to_replace_without_force(world: World) -> None:
    sample_command(world.sample_options())
    with pytest.raises(RunError, match="--force"):
        sample_command(world.sample_options())
    sample_command(world.sample_options(force=True))


def test_sample_refuses_a_run_from_another_golden(world: World) -> None:
    world.golden.write_text(
        world.golden.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(RunError, match="golden sha256"):
        build_sample(world.sample_options())


async def test_rate_sheet_refuses_a_folder_inside_the_repo(world: World) -> None:
    sample_command(world.sample_options())
    inside = Path(__file__).resolve().parent / "rate_sheet_must_not_exist"
    with pytest.raises(RunError, match="inside the repository"):
        await rate_sheet_command(world.sheet_options(inside), fake_services())
    assert not inside.exists()


async def test_rate_sheet_is_blind_and_complete(world: World) -> None:
    sample_command(world.sample_options())
    out = world.tmp / "sheet_out"
    await rate_sheet_command(world.sheet_options(out), fake_services())
    sheet = (out / "sheet.md").read_text(encoding="utf-8")
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    assert JUDGE_RUBRIC in sheet
    assert sheet.count("## item ") == 40
    assert "## item 01" in sheet and "## item 40" in sheet
    assert "ALPHA-ZERO sentinel" in sheet  # the evidence is shown
    assert "ANSWER-TEXT" in sheet  # the answer is shown
    # "factual" and "table" are ordinary words, so only the multi-word type names count.
    type_names = [t.value for t in QuestionType if "_" in t.value]
    for secret in (*RUNS, "v1", "v2", "qwen", *type_names):
        assert secret not in sheet
    assert "ratings_raw.jsonl" in sheet
    assert sorted(key, key=int) == [str(n) for n in range(1, 41)]
    sample = load_sample(world.sample_path)
    assert {(v["run"], v["id"]) for v in key.values()} == {
        (e.run, e.id) for e in sample.entries
    }
    ids_in_key_order = [v["id"] for v in key.values()]
    assert ids_in_key_order != sorted(ids_in_key_order)  # shuffled
    first = key["1"]
    assert f"ANSWER-TEXT-{RUNS.index(first['run'])} {first['id']}" in sheet


async def test_rate_sheet_stops_when_an_answer_changed(world: World) -> None:
    sample_command(world.sample_options())
    save_gen_run(
        world.run(RUNS[0], suffix=" edited"), world.gen_runs / f"{RUNS[0]}.json"
    )
    with pytest.raises(SampleFormatError, match="changed since"):
        await rate_sheet_command(
            world.sheet_options(world.tmp / "out"), fake_services()
        )


def test_render_rate_sheet_numbers_items_in_order() -> None:
    items = [
        JudgeItem("q1", "First?", "[1] E one", "A one [1]."),
        JudgeItem("q2", "Second?", "[1] E two", "A two [1]."),
    ]
    sheet = render_rate_sheet(items)
    assert sheet.index("## item 01") < sheet.index("First?") < sheet.index("## item 02")
    assert "q1" not in sheet and "q2" not in sheet


def test_rating_criteria_match_the_judge() -> None:
    assert RATING_CRITERIA == CRITERIA


def _raw_lines(**changes: dict[str, Any]) -> list[dict[str, Any]]:
    lines = []
    for number in range(1, 41):
        line: dict[str, Any] = {
            "item": number,
            "faithful": True,
            "citations_correct": True,
            "relevant": True,
            "says_not_covered": False,
            "note": "fine",
        }
        line.update(changes.get(str(number), {}))
        lines.append(line)
    return lines


def _write_import_files(
    tmp: Path, lines: list[dict[str, Any]]
) -> tuple[Path, Path, dict[str, Any]]:
    key = {str(n): {"run": RUNS[n % 3], "id": f"q{n:03d}"} for n in range(1, 41)}
    key_path = tmp / "key.json"
    key_path.write_text(json.dumps(key), encoding="utf-8")
    raw = tmp / "ratings_raw.jsonl"
    raw.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    return raw, key_path, key


def test_rate_import_round_trips_through_load_ratings(tmp_path: Path) -> None:
    lines = _raw_lines(**{"3": {"faithful": False, "says_not_covered": True}})
    raw, key_path, key = _write_import_files(tmp_path, lines)
    out = tmp_path / "ratings" / "claude.jsonl"
    rate_import_command(raw, key_path, out)
    ratings = load_ratings(out)
    assert len(ratings) == 40
    third = next(r for r in ratings if r.id == "q003")
    assert third.run == key["3"]["run"]
    assert third.faithful is False and third.says_not_covered is True
    assert next(r for r in ratings if r.id == "q004").faithful is True
    first_line = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert "not human-verified" in first_line["meta"]["note"]
    with pytest.raises(RatingsImportError, match="--force"):
        rate_import_command(raw, key_path, out)
    rate_import_command(raw, key_path, out, force=True)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("missing", "missing item"),
        ("twice", "rated twice"),
        ("unknown", "unknown item"),
        ("not_bool", "must be true or false"),
        ("long_note", "note must be"),
        ("extra", "unexpected field"),
    ],
)
def test_rate_import_refuses_bad_input(
    tmp_path: Path, change: str, message: str
) -> None:
    lines = _raw_lines()
    if change == "missing":
        lines.pop()
    elif change == "twice":
        lines.append(dict(lines[0]))
    elif change == "unknown":
        lines[0]["item"] = 99
    elif change == "not_bool":
        lines[0]["faithful"] = "yes"
    elif change == "long_note":
        lines[0]["note"] = "x" * 201
    elif change == "extra":
        lines[0]["reason"] = "nope"
    raw, key_path, _ = _write_import_files(tmp_path, lines)
    out = tmp_path / "claude.jsonl"
    with pytest.raises(RatingsImportError, match=message):
        rate_import_command(raw, key_path, out)
    assert not out.exists()
