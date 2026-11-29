"""Tests for the judge, scoring and generation comparison (app.evaluation.judge).

Fakes only: an in-memory async Qdrant and a fake judge. No Qdrant, Gemini or network;
the rate limit spacing runs on a fake clock, so nothing waits. The golden set and the
judge are LLM-made, not human-verified; these tests only check the code.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.evaluation.gen_report import (
    JUDGE_CAVEAT,
    render_agreement,
    render_gen_comparison,
    render_stability,
)
from app.evaluation.generation import AnswerRecord, GenRun, save_gen_run
from app.evaluation.golden import QuestionType, golden_sha256
from app.evaluation.judge import (
    CRITERIA,
    DEFAULT_JUDGE_MODEL,
    JUDGE_PROMPT_TEMPLATE,
    JUDGE_RUBRIC,
    SPACING_SECONDS,
    JudgementRecord,
    JudgementsFormatError,
    JudgementsIncompleteError,
    JudgeOptions,
    JudgePassStoppedError,
    JudgeServices,
    JudgeVerdict,
    StabilityOptions,
    agreement_command,
    answer_passes,
    answer_sha256,
    compare_command,
    compare_gen_runs,
    is_rate_limit_error,
    judge_command,
    judge_config_sha256,
    judgements_path,
    load_judgements,
    load_ratings,
    load_scored_run,
    pick_sample,
    render_judge_prompt,
    run_rates,
    stability_command,
)
from app.evaluation.runner import RunError
from app.llm.gemini import StructuredOutputError
from app.retrieval.ingestion import point_id

JUDGE = "gemini-3.5-flash-lite"
CHUNK_TEXT = {
    ("alpha", 0): "ALPHA-ZERO sentinel passage about beam search width.",
    ("alpha", 1): "ALPHA-ONE sentinel passage about the training schedule.",
    ("beta", 3): "BETA-THREE sentinel passage about calibration curves.",
}
GOLDEN_ROWS = [
    {"id": "q001", "question": "What beam size is used?", "type": "factual"},
    {"id": "q002", "question": "How is the model trained?", "type": "paraphrased"},
    {"id": "q003", "question": "What is the capital of France?", "type": "off_corpus"},
    {"id": "q004", "question": "Which table lists the scores?", "type": "table"},
]
EVIDENCE = {
    "q001": [("alpha", 0), ("alpha", 1)],
    "q002": [("beta", 3)],
    "q003": [("alpha", 0)],
    "q004": [("alpha", 1), ("beta", 3)],
}
ANSWERS = {
    "q001": "The beam size is 5 [1].",
    "q002": "It is trained for ten epochs [1].",
    "q003": "The provided papers do not cover this question.",
    "q004": "Table 2 lists them [2].",
}

GOOD = JudgeVerdict(
    faithful=True,
    citations_correct=True,
    relevant=True,
    says_not_covered=False,
    unsupported_claims=[],
    reason="ok",
)
NOT_COVERED = JudgeVerdict(
    faithful=True,
    citations_correct=True,
    relevant=False,
    says_not_covered=True,
    unsupported_claims=[],
    reason="says not covered",
)


def verdict(**changes: Any) -> JudgeVerdict:
    return GOOD.model_copy(update=changes)


# ---------------------------------------------------------------------------
# Doubles and builders
# ---------------------------------------------------------------------------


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
        self.retrieve_calls = 0
        self.closed = False

    async def retrieve(self, **kwargs: Any) -> list[SimpleNamespace]:
        self.retrieve_calls += 1
        wanted = set(kwargs["ids"])
        return [p for p in self.points if p.id in wanted]

    async def close(self) -> None:
        self.closed = True


class RateLimitError(Exception):
    code = 429


class FakeJudge:
    """Async context manager with `generate_structured`; scripted per call."""

    def __init__(
        self,
        answer: Callable[[str, int], JudgeVerdict | Exception] | None = None,
    ) -> None:
        self.answer = answer or (lambda prompt, n: GOOD)
        self.prompts: list[str] = []
        self.temperatures: list[float | None] = []
        self.models: list[str] = []

    async def __aenter__(self) -> FakeJudge:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def generate_structured(
        self,
        prompt: str,
        response_model: type[JudgeVerdict],
        *,
        temperature: float | None = None,
    ) -> JudgeVerdict:
        assert response_model is JudgeVerdict
        self.prompts.append(prompt)
        self.temperatures.append(temperature)
        result = self.answer(prompt, len(self.prompts))
        if isinstance(result, Exception):
            raise result
        return result


class Clock:
    """A fake clock: `sleep` moves time forward and records the wait."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def write_golden(path: Path) -> str:
    path.write_text(
        "\n".join(json.dumps(r) for r in GOLDEN_ROWS) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return golden_sha256(path)


def make_gen_run(
    name: str,
    golden_sha: str,
    answers: dict[str, str] | None = None,
    *,
    status: str = "ok",
    total_ms: float = 1000.0,
) -> GenRun:
    chosen = answers or ANSWERS
    rows = {r["id"]: QuestionType(r["type"]) for r in GOLDEN_ROWS}
    return GenRun(
        meta={
            "name": name,
            "generator": {"provider": "ollama", "model": "fake"},
            "prompt": {"name": "v1", "sha256": "0" * 64},
            "retrieval": {
                "run": "no_such_retrieval_run",
                "golden_sha256": golden_sha,
                "collection": "papers",
                "top_k": 5,
            },
            "git_version": "abc1234",
        },
        questions=tuple(
            AnswerRecord(
                id=qid,
                type=rows[qid],
                evidence=tuple(EVIDENCE[qid]),
                answer=text,
                first_token_ms=100.0,
                total_ms=total_ms,
                citation_check={"status": status},
            )
            for qid, text in chosen.items()
        ),
    )


class Setup:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.golden = tmp_path / "golden.jsonl"
        self.golden_sha = write_golden(self.golden)
        self.gen_runs = tmp_path / "gen_runs"
        self.judgements = tmp_path / "judgements"
        self.runs_dir = tmp_path / "runs"
        self.qdrant = FakeQdrant()
        self.judge = FakeJudge()
        self.clock = Clock()
        self.judge_models: list[str] = []
        self.services = JudgeServices(
            client_factory=lambda: self.qdrant,  # type: ignore[arg-type, return-value]
            judge_factory=self._make_judge,
            sleep=self.clock.sleep,
            clock=self.clock,
        )
        self.add_run("run_a")

    def _make_judge(self, model: str) -> FakeJudge:
        self.judge_models.append(model)
        return self.judge

    def add_run(
        self, name: str, answers: dict[str, str] | None = None, **kwargs: Any
    ) -> GenRun:
        run = make_gen_run(name, self.golden_sha, answers, **kwargs)
        save_gen_run(run, self.gen_runs / f"{name}.json")
        return run

    def options(self, run: str = "run_a", **overrides: Any) -> JudgeOptions:
        params: dict[str, Any] = {
            "run": run,
            "golden_path": self.golden,
            "runs_dir": self.runs_dir,
            "gen_runs_dir": self.gen_runs,
            "judgements_dir": self.judgements,
        }
        params.update(overrides)
        return JudgeOptions(**params)

    def file(self, run: str = "run_a", model: str = JUDGE) -> Path:
        return judgements_path(self.judgements, run, model)


# ---------------------------------------------------------------------------
# Rubric, prompt, schema and hashes
# ---------------------------------------------------------------------------


def test_rubric_names_the_four_criteria_and_the_not_covered_rule() -> None:
    for name in CRITERIA:
        assert name in JUDGE_RUBRIC
    assert "unsupported_claims" in JUDGE_RUBRIC
    assert "counts as faithful and as citations_correct" in JUDGE_RUBRIC
    assert "{" not in JUDGE_RUBRIC and "}" not in JUDGE_RUBRIC


def test_rubric_counts_grouped_markers_in_the_citations_question() -> None:
    sentence = (
        "Markers grouped at the end of a paragraph count for every sentence in that "
        "paragraph."
    )
    citations = JUDGE_RUBRIC.split("2. citations_correct:")[1].split("3. relevant:")[0]
    assert citations.count(sentence) == 1
    assert JUDGE_RUBRIC.count(sentence) == 1


def test_rubric_prompt_and_config_hashes_are_pinned() -> None:
    """The counted verdicts of Phase 11 carry these hashes. A change here makes every
    stored verdict stale: judge again, then pin the new values."""
    assert hashlib.sha256(JUDGE_PROMPT_TEMPLATE.encode("utf-8")).hexdigest() == (
        "33d1e9869f5e969ad9b1ae9cccacebd32752540c90a852e7a6c831c90e2b1f17"
    )
    assert judge_config_sha256(DEFAULT_JUDGE_MODEL) == (
        "63c235df2eb79584a9807fa41c06cd99b1cb3a99b6138f2fa7a6407fe9629d21"
    )


def test_prompt_holds_the_rubric_word_for_word_and_the_three_inputs() -> None:
    prompt = render_judge_prompt("What?", "[1] Title\ntext", "An answer [1].")
    assert JUDGE_RUBRIC in prompt
    assert "What?" in prompt and "[1] Title\ntext" in prompt
    assert "An answer [1]." in prompt
    assert JUDGE_PROMPT_TEMPLATE.startswith(JUDGE_RUBRIC)


def test_verdict_schema_limits_claims_and_reason() -> None:
    schema = JudgeVerdict.model_json_schema()
    claims = schema["properties"]["unsupported_claims"]
    assert claims["maxItems"] == 3
    assert claims["items"]["maxLength"] == 300
    assert schema["properties"]["reason"]["maxLength"] == 500
    assert set(schema["required"]) >= set(CRITERIA) | {"unsupported_claims", "reason"}


def test_a_small_overrun_is_cut_not_rejected() -> None:
    parsed = JudgeVerdict.model_validate(
        {
            **GOOD.model_dump(),
            "unsupported_claims": ["x" * 400, "b", "c", "d", "e"],
            "reason": "r" * 900,
        }
    )
    assert len(parsed.unsupported_claims) == 3
    assert len(parsed.unsupported_claims[0]) == 300
    assert len(parsed.reason) == 500


def test_config_hash_changes_with_model_and_temperature() -> None:
    base = judge_config_sha256(JUDGE)
    assert judge_config_sha256(JUDGE) == base
    assert judge_config_sha256("gemini-3.1-flash-lite") != base
    assert judge_config_sha256(JUDGE, 0.5) != base


def test_rate_limit_detection() -> None:
    assert is_rate_limit_error(RateLimitError("x"))
    assert is_rate_limit_error(RuntimeError("429 RESOURCE_EXHAUSTED quota"))
    assert not is_rate_limit_error(ConnectionError("reset"))


# ---------------------------------------------------------------------------
# The judge pass
# ---------------------------------------------------------------------------


async def test_pass_writes_one_verdict_per_answer_with_hashes(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    lines = await judge_command(setup.options(), setup.services)
    assert "4 judged, 0 skipped" in lines[0]
    path = setup.file()
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert set(raw[0]) == {"meta"}
    meta = raw[0]["meta"]
    assert meta["judge_model"] == JUDGE
    assert meta["temperature"] == 0.0
    assert meta["schema_version"] == "1"
    assert meta["config_sha256"] == judge_config_sha256(JUDGE)
    assert "no human rater" in meta["note"]
    rows = {r["id"]: r for r in raw[1:]}
    assert set(rows) == {"q001", "q002", "q003", "q004"}
    assert rows["q001"]["answer_sha256"] == answer_sha256(ANSWERS["q001"])
    assert rows["q001"]["verdict"]["faithful"] is True
    assert setup.judge.temperatures == [0.0] * 4
    assert setup.judge_models == [JUDGE]
    assert setup.qdrant.closed


async def test_judge_sees_the_evidence_exactly_as_the_generator_did(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path)
    await judge_command(setup.options(questions=("q004",)), setup.services)
    (prompt,) = setup.judge.prompts
    expected_evidence = (
        f"[1] Title of alpha — Section 1 (p. 3)\n{CHUNK_TEXT[('alpha', 1)]}\n\n"
        f"[2] Title of beta — Section 3 (p. 5)\n{CHUNK_TEXT[('beta', 3)]}"
    )
    assert prompt == render_judge_prompt(
        "Which table lists the scores?", expected_evidence, ANSWERS["q004"]
    )


async def test_no_chunk_text_is_written_to_disk(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    await judge_command(setup.options(), setup.services)
    text = setup.file().read_text(encoding="utf-8")
    for chunk in CHUNK_TEXT.values():
        assert chunk not in text
    for path in tmp_path.rglob("*"):
        if path.is_file() and path.name != "golden.jsonl":
            content = path.read_text(encoding="utf-8")
            assert all(chunk not in content for chunk in CHUNK_TEXT.values())


async def test_a_second_pass_skips_everything_already_judged(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    await judge_command(setup.options(), setup.services)
    calls = len(setup.judge.prompts)
    qdrant_calls = setup.qdrant.retrieve_calls
    lines = await judge_command(setup.options(), setup.services)
    assert "0 judged, 4 skipped" in lines[0]
    assert len(setup.judge.prompts) == calls
    assert setup.qdrant.retrieve_calls == qdrant_calls  # nothing to rebuild


async def test_only_a_changed_answer_is_judged_again(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    await judge_command(setup.options(), setup.services)
    changed = dict(ANSWERS, q002="A different answer [1].")
    setup.add_run("run_a", changed)
    lines = await judge_command(setup.options(), setup.services)
    assert "1 judged, 3 skipped" in lines[0]
    assert "A different answer [1]." in setup.judge.prompts[-1]


async def test_another_judge_model_has_its_own_file_and_judges_all(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path)
    await judge_command(setup.options(), setup.services)
    other = "gemini-3.1-flash-lite"
    await judge_command(setup.options(judge_model=other), setup.services)
    assert setup.file(model=other).is_file()
    assert setup.file().name == "run_a__gemini-3.5-flash-lite.jsonl"
    assert len(setup.judge.prompts) == 8


async def test_a_rate_limit_stops_cleanly_and_the_pass_resumes(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.judge.answer = lambda prompt, n: RateLimitError("quota") if n == 3 else GOOD
    with pytest.raises(JudgePassStoppedError, match="rate limit reached"):
        await judge_command(setup.options(), setup.services)
    kept = load_judgements(setup.file())
    assert sorted(kept.records) == ["q001", "q002"]  # finished verdicts survive

    setup.judge.answer = lambda prompt, n: GOOD
    setup.judge.prompts.clear()
    lines = await judge_command(setup.options(), setup.services)
    assert "2 judged, 2 skipped" in lines[0]
    assert len(setup.judge.prompts) == 2


async def test_another_call_error_also_stops_cleanly(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.judge.answer = lambda p, n: ConnectionError("reset") if n == 2 else GOOD
    with pytest.raises(JudgePassStoppedError, match="call failed"):
        await judge_command(setup.options(), setup.services)
    assert sorted(load_judgements(setup.file()).records) == ["q001"]


async def test_a_malformed_verdict_is_retried_once(tmp_path: Path) -> None:
    setup = Setup(tmp_path)

    def answer(prompt: str, n: int) -> JudgeVerdict | Exception:
        return StructuredOutputError("not json") if n == 1 else GOOD

    setup.judge.answer = answer
    await judge_command(setup.options(questions=("q001",)), setup.services)
    assert len(setup.judge.prompts) == 2
    record = load_judgements(setup.file()).records["q001"]
    assert record.verdict == GOOD and record.error is None


async def test_two_malformed_verdicts_are_recorded_as_judge_error(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path)
    setup.judge.answer = lambda p, n: StructuredOutputError("not json")
    lines = await judge_command(
        setup.options(questions=("q001", "q002")), setup.services
    )
    assert "0 judged" in lines[0] and "2 judge_error" in lines[0]
    assert len(setup.judge.prompts) == 4  # two tries per answer
    record = load_judgements(setup.file()).records["q001"]
    assert record.verdict is None
    assert record.error is not None and record.error.startswith("judge_error")

    # A repeated pass tries the failed answers again.
    setup.judge.answer = lambda p, n: GOOD
    lines = await judge_command(
        setup.options(questions=("q001", "q002")), setup.services
    )
    assert "2 judged, 0 skipped" in lines[0]


async def test_calls_are_spaced_to_fifteen_a_minute(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    await judge_command(setup.options(), setup.services)
    assert SPACING_SECONDS == 4.0
    assert setup.clock.sleeps == [4.0, 4.0, 4.0]  # nothing before the first call


async def test_spacing_counts_the_retry_and_is_configurable(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.services.spacing_s = 0.0
    await judge_command(setup.options(), setup.services)
    assert setup.clock.sleeps == []


async def test_a_run_made_on_another_golden_file_is_refused(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.golden.write_text(
        json.dumps(GOLDEN_ROWS[0]) + "\n", encoding="utf-8", newline="\n"
    )
    with pytest.raises(RunError, match="golden sha256"):
        await judge_command(setup.options(), setup.services)
    assert setup.judge.prompts == []


async def test_unknown_run_and_unknown_question(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    with pytest.raises(RunError, match="not found"):
        await judge_command(setup.options(run="nope"), setup.services)
    with pytest.raises(RunError, match="no answer for: q999"):
        await judge_command(setup.options(questions=("q999",)), setup.services)


async def test_a_missing_chunk_stops_before_any_judge_call(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.qdrant.points = setup.qdrant.points[:1]
    with pytest.raises(RunError, match="chunks missing"):
        await judge_command(setup.options(), setup.services)
    assert setup.judge.prompts == []


def test_judgement_file_roundtrip_and_errors(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(JudgementsFormatError, match="line 1"):
        load_judgements(path)
    path.write_text('{"meta": {}}\n{"id": "q1"}\n', encoding="utf-8")
    with pytest.raises(JudgementsFormatError, match="line 2"):
        load_judgements(path)
    path.write_text("", encoding="utf-8")
    with pytest.raises(JudgementsFormatError, match="empty"):
        load_judgements(path)


# ---------------------------------------------------------------------------
# "Answer passes"
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "qtype", "expected"),
    [
        ({}, QuestionType.FACTUAL, True),
        ({"faithful": False}, QuestionType.FACTUAL, False),
        ({"citations_correct": False}, QuestionType.TABLE, False),
        ({"relevant": False}, QuestionType.CROSS_PAPER, False),
        ({"says_not_covered": True}, QuestionType.FACTUAL, False),
        # Off-corpus: must say "not covered" and claim nothing unsupported.
        ({"says_not_covered": True}, QuestionType.OFF_CORPUS, True),
        ({}, QuestionType.OFF_CORPUS, False),
        ({"says_not_covered": True, "faithful": False}, QuestionType.OFF_CORPUS, False),
        # The on-corpus criteria relevant and citations do not matter off-corpus.
        (
            {"says_not_covered": True, "relevant": False, "citations_correct": False},
            QuestionType.OFF_CORPUS,
            True,
        ),
    ],
)
def test_answer_passes_rule(
    changes: dict[str, Any], qtype: QuestionType, expected: bool
) -> None:
    assert answer_passes(verdict(**changes), qtype) is expected


# ---------------------------------------------------------------------------
# Scoring and comparison
# ---------------------------------------------------------------------------

PASSING = {
    "q001": GOOD,
    "q002": GOOD,
    "q003": NOT_COVERED,
    "q004": GOOD,
}


def write_judgements(
    setup: Setup,
    run_name: str,
    verdicts: dict[str, JudgeVerdict | None],
    *,
    model: str = JUDGE,
    answers: dict[str, str] | None = None,
    error: str = "judge_error: bad",
) -> None:
    from app.evaluation.judge import Judgements, save_judgements

    chosen = answers or ANSWERS
    records = {
        qid: JudgementRecord(
            id=qid,
            answer_sha256=answer_sha256(chosen[qid]),
            config_sha256=judge_config_sha256(model),
            verdict=v,
            error=None if v else error,
        )
        for qid, v in verdicts.items()
    }
    save_judgements(
        Judgements({"run": run_name, "judge_model": model}, records),
        setup.file(run_name, model),
    )


def load(setup: Setup, name: str) -> Any:
    return load_scored_run(
        name,
        judge_model=JUDGE,
        golden_path=setup.golden,
        gen_runs_dir=setup.gen_runs,
        judgements_dir=setup.judgements,
    )


def test_scoring_joins_verdicts_and_types(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    write_judgements(setup, "run_a", PASSING)
    scored = load(setup, "run_a")
    assert [a.passes for a in scored.answers] == [True, True, True, True]
    assert [a.type for a in scored.answers][2] is QuestionType.OFF_CORPUS


def test_scoring_refuses_a_missing_verdict(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    write_judgements(setup, "run_a", {k: v for k, v in PASSING.items() if k != "q004"})
    with pytest.raises(JudgementsIncompleteError, match="q004: no verdict"):
        load(setup, "run_a")


def test_scoring_refuses_a_failed_verdict(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    write_judgements(setup, "run_a", {**PASSING, "q002": None})
    with pytest.raises(JudgementsIncompleteError, match="q002: judge_error"):
        load(setup, "run_a")


def test_scoring_refuses_a_stale_verdict(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    write_judgements(setup, "run_a", PASSING, answers=dict(ANSWERS, q001="older"))
    with pytest.raises(JudgementsIncompleteError, match="answer changed"):
        load(setup, "run_a")
    write_judgements(setup, "run_a", PASSING, model="gemini-3.1-flash-lite")
    other = setup.file("run_a", "gemini-3.1-flash-lite")
    setup.file().write_text(other.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(JudgementsIncompleteError, match="another judge config"):
        load(setup, "run_a")


def test_scoring_refuses_a_run_without_a_judgement_file(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    with pytest.raises(JudgementsIncompleteError, match="no judgement file"):
        load(setup, "run_a")


def test_rates_split_on_and_off_corpus(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    write_judgements(
        setup,
        "run_a",
        {
            "q001": verdict(faithful=False),
            "q002": verdict(says_not_covered=True),  # false not-covered
            "q003": NOT_COVERED,
            "q004": GOOD,
        },
    )
    rates = run_rates(load(setup, "run_a"))
    assert rates.n == 4
    assert rates.passes == pytest.approx(0.5)  # q003 and q004
    assert rates.on.n == 3 and rates.off.n == 1
    assert rates.on.passes == pytest.approx(1 / 3)
    assert rates.on.faithful == pytest.approx(2 / 3)
    assert rates.on.says_not_covered == pytest.approx(1 / 3)  # false not-covered
    assert rates.off.says_not_covered == 1.0  # correct not-covered
    assert rates.citation_rule_ok == 1.0
    assert rates.total_ms == (1000.0, 1000.0)


def test_rule_status_not_covered_counts_as_passed(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.add_run("run_a", status="bad_marker")
    write_judgements(setup, "run_a", PASSING)
    assert run_rates(load(setup, "run_a")).citation_rule_ok == 0.0
    setup.add_run("run_a", status="not_covered")
    assert run_rates(load(setup, "run_a")).citation_rule_ok == 1.0


async def test_compare_adopts_a_clearly_better_run(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.add_run("run_b")
    bad = verdict(faithful=False)
    write_judgements(
        setup, "run_a", {"q001": bad, "q002": bad, "q003": GOOD, "q004": bad}
    )
    write_judgements(setup, "run_b", PASSING)
    comparison = await compare_command(
        "run_a",
        "run_b",
        judge_model=JUDGE,
        golden_path=setup.golden,
        gen_runs_dir=setup.gen_runs,
        judgements_dir=setup.judgements,
    )
    assert comparison.paired.n == 4  # all questions, off-corpus included
    assert comparison.paired.mean_a == 0.0 and comparison.paired.mean_b == 1.0
    assert comparison.paired.lo > 0
    assert comparison.verdict.adopt
    assert (comparison.paired.wins, comparison.paired.losses) == (4, 0)


async def test_compare_does_not_adopt_identical_runs_and_rejects_a_worse_type(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path)
    setup.add_run("run_b")
    write_judgements(setup, "run_a", PASSING)
    write_judgements(setup, "run_b", PASSING)
    same = compare_gen_runs(load(setup, "run_a"), load(setup, "run_b"))
    assert not same.verdict.adopt and same.paired.ties == 4

    # B is worse on the table question only: lower end of the range is not above 0.
    write_judgements(setup, "run_b", {**PASSING, "q004": verdict(relevant=False)})
    worse = compare_gen_runs(load(setup, "run_a"), load(setup, "run_b"))
    assert not worse.verdict.adopt
    assert QuestionType.TABLE in worse.verdict.clearly_worse


def test_compare_refuses_runs_with_other_questions(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.add_run("run_b", {k: v for k, v in ANSWERS.items() if k != "q004"})
    write_judgements(setup, "run_a", PASSING)
    write_judgements(setup, "run_b", {k: v for k, v in PASSING.items() if k != "q004"})
    with pytest.raises(RunError, match="different questions"):
        compare_gen_runs(load(setup, "run_a"), load(setup, "run_b"))


async def test_compare_refuses_an_unjudged_run(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.add_run("run_b")
    write_judgements(setup, "run_a", PASSING)
    with pytest.raises(JudgementsIncompleteError, match="run_b"):
        await compare_command(
            "run_a",
            "run_b",
            judge_model=JUDGE,
            golden_path=setup.golden,
            gen_runs_dir=setup.gen_runs,
            judgements_dir=setup.judgements,
        )
    write_judgements(setup, "run_b", {**PASSING, "q001": None})
    with pytest.raises(JudgementsIncompleteError, match="q001"):
        await compare_command(
            "run_a",
            "run_b",
            judge_model=JUDGE,
            golden_path=setup.golden,
            gen_runs_dir=setup.gen_runs,
            judgements_dir=setup.judgements,
        )


def test_comparison_report_states_the_caveats_and_the_rates(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    setup.add_run("run_b")
    write_judgements(setup, "run_a", PASSING)
    write_judgements(setup, "run_b", PASSING)
    text = render_gen_comparison(
        compare_gen_runs(load(setup, "run_a"), load(setup, "run_b"))
    )
    assert JUDGE_CAVEAT in text
    assert "no human rater" in text and "LLM-labelled" in text
    for label in (
        "Answer passes, all questions",
        "Says not covered, off-corpus (correct)",
        "Says not covered, on-corpus (false)",
        "Citation rule passed, all",
        "Answer time ms, median / 90th percentile",
        "Faithful, on-corpus",
        "Citations correct, on-corpus",
        "Relevant, on-corpus",
    ):
        assert label in text
    assert "A stays" in text
    assert text.isascii()  # no emoji or decorative symbols


# ---------------------------------------------------------------------------
# Ratings and agreement
# ---------------------------------------------------------------------------


def write_ratings(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n"
    )
    return path


def rating(run: str, qid: str, v: JudgeVerdict) -> dict[str, Any]:
    return {"run": run, "id": qid, **{n: getattr(v, n) for n in CRITERIA}}


def test_ratings_file_errors(tmp_path: Path) -> None:
    bad = write_ratings(tmp_path / "r.jsonl", [{"run": "a", "id": "q1"}])
    with pytest.raises(JudgementsFormatError, match="line 1"):
        load_ratings(bad)
    notbool = write_ratings(
        tmp_path / "r2.jsonl", [{"run": "a", "id": "q1", **dict.fromkeys(CRITERIA, 1)}]
    )
    with pytest.raises(JudgementsFormatError, match="true or false"):
        load_ratings(notbool)
    twice = write_ratings(
        tmp_path / "r3.jsonl", [rating("a", "q1", GOOD), rating("a", "q1", GOOD)]
    )
    with pytest.raises(JudgementsFormatError, match="rated twice"):
        load_ratings(twice)
    empty = tmp_path / "r4.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(JudgementsFormatError, match="no ratings"):
        load_ratings(empty)


def test_agreement_per_criterion_and_answer_passes(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    judged = {
        "q001": GOOD,
        "q002": verdict(faithful=False),
        "q003": NOT_COVERED,
        "q004": verdict(relevant=False),
    }
    write_judgements(setup, "run_a", judged)
    # Claude agrees everywhere except "relevant" on q001.
    rated = {**judged, "q001": verdict(relevant=False)}
    ratings = write_ratings(
        tmp_path / "ratings.jsonl", [rating("run_a", q, v) for q, v in rated.items()]
    )
    report = agreement_command(ratings, [setup.file()], golden_path=setup.golden)
    assert report.n == 4 and report.n_off_corpus == 1
    assert report.per_criterion["faithful"].agreement == 1.0
    assert report.per_criterion["faithful"].kappa == pytest.approx(1.0)
    assert report.per_criterion["relevant"].agreement == 0.75
    # citations_correct is True for every item on both sides: undefined, not 0.
    constant = report.per_criterion["citations_correct"]
    assert constant.kappa is None and constant.undefined is not None
    assert "answer_passes" in report.per_criterion
    text = render_agreement(report)
    assert JUDGE_CAVEAT in text
    assert "undefined" in text
    assert "answer_passes" in text


def test_agreement_refuses_a_rating_without_a_verdict(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    write_judgements(setup, "run_a", {"q001": GOOD})
    ratings = write_ratings(
        tmp_path / "ratings.jsonl",
        [rating("run_a", "q001", GOOD), rating("run_a", "q002", GOOD)],
    )
    with pytest.raises(JudgementsIncompleteError, match="run_a/q002"):
        agreement_command(ratings, [setup.file()], golden_path=setup.golden)


# ---------------------------------------------------------------------------
# Stability
# ---------------------------------------------------------------------------


def test_pick_sample_is_seeded_sorted_and_capped() -> None:
    ids = [f"q{i:03d}" for i in range(1, 66)]
    first = pick_sample(ids, 20, 0)
    assert first == pick_sample(list(reversed(ids)), 20, 0)
    assert first == sorted(first) and len(set(first)) == 20
    assert first != pick_sample(ids, 20, 1)
    assert pick_sample(ids[:5], 20, 0) == sorted(ids[:5])


def stability_options(setup: Setup, **overrides: Any) -> StabilityOptions:
    params: dict[str, Any] = {
        "run": "run_a",
        "sample": 3,
        "golden_path": setup.golden,
        "runs_dir": setup.runs_dir,
        "gen_runs_dir": setup.gen_runs,
        "judgements_dir": setup.judgements,
    }
    params.update(overrides)
    return StabilityOptions(**params)


async def test_stability_counts_identical_verdicts_per_criterion(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path)
    write_judgements(setup, "run_a", PASSING)
    sample = pick_sample(list(PASSING), 3, 0)
    flipped = sample[0]

    def answer(prompt: str, n: int) -> JudgeVerdict:
        # The judge changes its mind on one criterion of one sampled answer.
        base = PASSING[sample[n - 1]]
        return (
            base.model_copy(update={"relevant": not base.relevant}) if n == 1 else base
        )

    setup.judge.answer = answer
    before = setup.file().read_text(encoding="utf-8")
    report = await stability_command(stability_options(setup), setup.services)
    assert report.sample_ids == tuple(sample)
    assert flipped == sample[0]
    assert report.per_criterion["relevant"].identical == 2
    assert report.per_criterion["faithful"].identical == 3
    assert report.all_identical.identical == 2 and report.all_identical.n == 3
    assert setup.file().read_text(encoding="utf-8") == before  # stored pass untouched
    text = render_stability(report)
    assert JUDGE_CAVEAT in text and "all four criteria" in text


async def test_stability_needs_a_finished_pass(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    with pytest.raises(JudgementsIncompleteError, match="no judgement file"):
        await stability_command(stability_options(setup), setup.services)


async def test_stability_stops_cleanly_on_a_rate_limit(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    write_judgements(setup, "run_a", PASSING)
    setup.judge.answer = lambda p, n: RateLimitError("quota")
    with pytest.raises(JudgePassStoppedError, match="stability stopped"):
        await stability_command(stability_options(setup), setup.services)


# ---------------------------------------------------------------------------
# The command line (main() runs its own event loop, so these are plain tests)
# ---------------------------------------------------------------------------


def cli_args(setup: Setup, *front: str) -> list[str]:
    return [*front, "--golden", str(setup.golden), *paths(setup)]


def paths(setup: Setup) -> list[str]:
    return [
        "--gen-runs-dir",
        str(setup.gen_runs),
        "--judgements-dir",
        str(setup.judgements),
    ]


def test_cli_judge_writes_the_file_and_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts import eval_generation as cli

    setup = Setup(tmp_path)
    code = cli.main(
        [
            "judge",
            "--run",
            "run_a",
            "--questions",
            "q001,q002",
            "--runs-dir",
            str(setup.runs_dir),
            "--golden",
            str(setup.golden),
            *paths(setup),
        ],
        judge_services=setup.services,
        load_env=lambda: None,
    )
    assert code == 0
    assert "2 judged" in capsys.readouterr().out
    assert sorted(load_judgements(setup.file()).records) == ["q001", "q002"]


def test_cli_judge_rate_limit_exits_one_and_keeps_verdicts(tmp_path: Path) -> None:
    from scripts import eval_generation as cli

    setup = Setup(tmp_path)
    setup.judge.answer = lambda p, n: RateLimitError("quota") if n == 2 else GOOD
    code = cli.main(
        cli_args(setup, "judge", "--run", "run_a", "--runs-dir", str(setup.runs_dir)),
        judge_services=setup.services,
        load_env=lambda: None,
    )
    assert code == 1
    assert sorted(load_judgements(setup.file()).records) == ["q001"]


def test_cli_compare_prints_and_writes_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts import eval_generation as cli

    setup = Setup(tmp_path)
    setup.add_run("run_b")
    write_judgements(setup, "run_a", PASSING)
    write_judgements(setup, "run_b", PASSING)
    out = tmp_path / "reports" / "cmp.md"
    code = cli.main(
        cli_args(setup, "compare", "run_a", "run_b", "--out", str(out)),
        load_env=lambda: None,
    )
    assert code == 0
    assert JUDGE_CAVEAT in out.read_text(encoding="utf-8")
    assert "Generation comparison" in capsys.readouterr().out


def test_cli_compare_refuses_an_unjudged_run(tmp_path: Path) -> None:
    from scripts import eval_generation as cli

    setup = Setup(tmp_path)
    setup.add_run("run_b")
    write_judgements(setup, "run_a", PASSING)
    code = cli.main(
        cli_args(setup, "compare", "run_a", "run_b"),
        load_env=lambda: None,
    )
    assert code == 1


def test_cli_agreement_and_stability(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts import eval_generation as cli

    setup = Setup(tmp_path)
    write_judgements(setup, "run_a", PASSING)
    ratings = write_ratings(
        tmp_path / "ratings.jsonl", [rating("run_a", q, v) for q, v in PASSING.items()]
    )
    code = cli.main(
        [
            "agreement",
            "--ratings",
            str(ratings),
            "--judgements",
            str(setup.file()),
            "--golden",
            str(setup.golden),
        ],
        load_env=lambda: None,
    )
    assert code == 0
    assert "Judge agreement" in capsys.readouterr().out

    setup.judge.answer = lambda p, n: PASSING[pick_sample(list(PASSING), 2, 0)[n - 1]]
    code = cli.main(
        cli_args(
            setup,
            "stability",
            "--run",
            "run_a",
            "--sample",
            "2",
            "--runs-dir",
            str(setup.runs_dir),
            "--spacing-seconds",
            "0",
        ),
        judge_services=setup.services,
        load_env=lambda: None,
    )
    assert code == 0
    assert "Judge stability" in capsys.readouterr().out


def test_cli_keeps_the_generate_command() -> None:
    from scripts import eval_generation as cli

    args = cli.build_parser().parse_args(
        ["generate", "--name", "n", "--generator", "ollama:x", "--prompt", "v1"]
    )
    assert args.command == "generate"
    for command in ("judge", "compare", "agreement", "stability"):
        assert command in cli.build_parser().format_help()


# ---------------------------------------------------------------------------
# Owner stops and the disagreement list in the reports (M2: S2.3, S2.7)
# ---------------------------------------------------------------------------


def agreement_of(tmp_path: Path, rated: dict[str, JudgeVerdict]) -> str:
    setup = Setup(tmp_path)
    judged = {
        "q001": GOOD,
        "q002": verdict(faithful=False),
        "q003": NOT_COVERED,
        "q004": GOOD,
    }
    write_judgements(setup, "run_a", judged)
    ratings = write_ratings(
        tmp_path / "ratings.jsonl",
        [rating("run_a", q, v) for q, v in {**judged, **rated}.items()],
    )
    return render_agreement(
        agreement_command(ratings, [setup.file()], golden_path=setup.golden)
    )


def test_agreement_report_lists_each_disagreement(tmp_path: Path) -> None:
    text = agreement_of(tmp_path, {"q001": verdict(relevant=False)})
    assert "## Disagreements" in text
    assert "| `run_a` | q001 | relevant | no | yes |" in text
    assert "| `run_a` | q001 | answer_passes | no | yes |" in text
    assert "q004" not in text
    assert "owner stop" not in text  # faithful agrees on every item


def test_agreement_report_without_disagreements_says_so(tmp_path: Path) -> None:
    assert "agree on every item" in agreement_of(tmp_path, {})


def test_agreement_report_says_owner_stop_on_a_low_faithful_kappa(
    tmp_path: Path,
) -> None:
    text = agreement_of(
        tmp_path,
        {"q001": verdict(faithful=False), "q002": verdict(faithful=True)},
    )
    assert "owner stop" in text
    assert "below 0.40" in text


def test_agreement_report_says_owner_stop_on_an_undefined_faithful_kappa(
    tmp_path: Path,
) -> None:
    text = agreement_of(tmp_path, {"q002": verdict(faithful=True)})
    assert "owner stop" in text
    assert "is undefined" in text


@pytest.mark.parametrize(
    ("answer_format", "candidate_passes", "stops"),
    [("occ", False, True), ("occ", True, False), (None, False, False)],
)
def test_comparison_report_says_owner_stop_only_for_a_clearly_worse_occ_run(
    tmp_path: Path, answer_format: str | None, candidate_passes: bool, stops: bool
) -> None:
    setup = Setup(tmp_path)
    run = make_gen_run("run_b", setup.golden_sha)
    if answer_format:
        run.meta["answer_format"] = answer_format
    save_gen_run(run, setup.gen_runs / "run_b.json")
    failing = dict.fromkeys(ANSWERS, verdict(faithful=False))
    write_judgements(setup, "run_a", PASSING)
    write_judgements(setup, "run_b", PASSING if candidate_passes else failing)
    text = render_gen_comparison(
        compare_gen_runs(load(setup, "run_a"), load(setup, "run_b"))
    )
    assert ("owner stop" in text) is stops
