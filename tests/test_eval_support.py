"""Tests for the support check measurement (app.evaluation.support_eval).

Fakes only: an in-memory async Qdrant, a fake NLI model behind the real
`SupportChecker`, and a fake clock. No Qdrant, Hugging Face, Gemini, Ollama or network.
The golden set, the judge and Claude's ratings are LLM-made, not human-verified; these
tests only check the code.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.evaluation.agreement import cohen_kappa
from app.evaluation.generation import AnswerRecord, GenRun, save_gen_run
from app.evaluation.golden import QuestionType, golden_sha256
from app.evaluation.judge import (
    DEFAULT_JUDGE_MODEL,
    JudgementRecord,
    Judgements,
    JudgeVerdict,
    answer_sha256,
    judge_config_sha256,
    judgements_path,
    save_judgements,
)
from app.evaluation.runner import RunError
from app.evaluation.support_eval import (
    METHODS,
    REFERENCES,
    AnswerMeasure,
    RunMeasure,
    SupportOptions,
    SupportReport,
    SupportServices,
    close_calls,
    compare_verdicts,
    copied_sentence,
    entailment_is_close,
    judge_agreement,
    marker_coverage,
    render_support,
    spread_grouped_markers,
    support_command,
)
from app.retrieval.ingestion import point_id
from app.workflow import grounding
from app.workflow.grounding import (
    NOT_COVERED_SENTENCE,
    NliModel,
    SupportChecker,
    SupportCheckError,
    check_citations,
)
from scripts.eval_generation import main

ALPHA_ZERO = "The sentinel passage zero describes a beam width used by decoders [4]."
ALPHA_ZERO_COPY = "The sentinel passage zero also reports a second plain finding."
ALPHA_ONE = "The sentinel passage one describes the training schedule of a model."
CHUNK_TEXT = {
    ("alpha", 0): f"{ALPHA_ZERO} {ALPHA_ZERO_COPY}",
    ("alpha", 1): ALPHA_ONE,
}
EVIDENCE = (("alpha", 0), ("alpha", 1))
GOLDEN_ROWS = [
    {"id": "q001", "question": "Question one?", "type": "factual"},
    {"id": "q002", "question": "Question two?", "type": "paraphrased"},
    {"id": "q003", "question": "Question three?", "type": "off_corpus"},
    {"id": "q004", "question": "Question four?", "type": "table"},
    {"id": "q005", "question": "Question five?", "type": "multi_section"},
]
ANSWERS = {
    # Markers grouped at the end: only the second sentence carries them.
    "q001": "Zebra claim holds. Yak claim holds [1][2].",
    # Both sentences marked; the second one is not entailed.
    "q002": "The otter claim fully holds [1]. The newt claim clearly fails [2].",
    "q003": NOT_COVERED_SENTENCE,
    "q004": "Mole claim has no marker.",
    # A marker before the last sentence: the unmarked one is not "grouped".
    "q005": "Lynx claim holds [1]. Ibis claim is bare.",
}
# Class order of the fake model output: contradiction, entailment, neutral.
ENTAILED = [0.02, 0.95, 0.03]
NEUTRAL = [0.05, 0.05, 0.90]
CLOSE_SUPPORTED = [0.05, 0.50, 0.45]
ROWS = {
    "Zebra claim holds.": NEUTRAL,
    "Yak claim holds.": CLOSE_SUPPORTED,
    "The otter claim fully holds.": ENTAILED,
    "The newt claim clearly fails.": NEUTRAL,
    "Lynx claim holds.": ENTAILED,
}
JUDGE_FAITHFUL = {
    "q001": True,
    "q002": False,
    "q003": True,
    "q004": False,
    "q005": False,
}
CLAUDE_FAITHFUL = {"q001": False, "q002": False}
SECONDS_PER_PAIR = 0.1
LOAD_SECONDS = 5.0
SENTENCE_WORDS = ("Zebra", "Yak", "otter", "newt", "Mole", "Lynx", "Ibis", "sentinel")


@pytest.fixture(autouse=True)
def _no_real_nli_model(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No test in this module downloads or loads a real NLI model."""

    def refuse(model_name: str) -> NliModel:
        raise AssertionError(f"a test tried to load the real NLI model {model_name!r}")

    monkeypatch.setattr(grounding, "_load_cross_encoder", refuse)
    yield


# ---------------------------------------------------------------------------
# Doubles and builders
# ---------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class FakeNli:
    """Scores by hypothesis; each scored pair moves the fake clock forward."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.pairs: list[tuple[str, str]] = []

    def predict(self, pairs: Any, /) -> list[list[float]]:
        self.pairs.extend(pairs)
        self.clock.now += SECONDS_PER_PAIR * len(pairs)
        return [
            ENTAILED if premise == hypothesis else ROWS.get(hypothesis, NEUTRAL)
            for premise, hypothesis in pairs
        ]


class FakeQdrant:
    def __init__(self) -> None:
        self.points = [
            SimpleNamespace(
                id=point_id(p, i),
                payload={
                    "paper_id": p,
                    "chunk_index": i,
                    "title": f"Title of {p}",
                    "text": text,
                },
            )
            for (p, i), text in CHUNK_TEXT.items()
        ]
        self.closed = 0

    async def retrieve(self, **kwargs: Any) -> list[SimpleNamespace]:
        if self.closed:  # like the real client: no request after close
            raise RuntimeError("the client has been closed")
        wanted = set(kwargs["ids"])
        return [p for p in self.points if p.id in wanted]

    async def close(self) -> None:
        self.closed += 1


class Setup:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.golden = tmp_path / "golden.jsonl"
        self.golden.write_text(
            "".join(json.dumps(r) + "\n" for r in GOLDEN_ROWS),
            encoding="utf-8",
            newline="\n",
        )
        self.golden_sha = golden_sha256(self.golden)
        self.gen_runs = tmp_path / "gen_runs"
        self.judgements = tmp_path / "judgements"
        self.ratings = tmp_path / "claude.jsonl"
        self.add_run("run_a")
        self.write_ratings(self.ratings, "run_a", CLAUDE_FAITHFUL)
        self.clock = Clock()
        self.qdrant = FakeQdrant()
        self.nli = FakeNli(self.clock)
        self.checkers = 0
        self.services = SupportServices(
            client_factory=lambda: self.qdrant,  # type: ignore[arg-type, return-value]
            checker_factory=self._checker,
            git=lambda args: "abc1234" if "rev-parse" in args else "",
            clock=self.clock,
        )

    def _load(self, model_name: str) -> NliModel:
        self.clock.now += LOAD_SECONDS
        return self.nli

    def _checker(self) -> SupportChecker:
        self.checkers += 1
        return SupportChecker("fake/nli", loader=self._load)

    def add_run(self, name: str) -> None:
        run = GenRun(
            meta={
                "name": name,
                "generator": {"provider": "ollama", "model": "fake"},
                "retrieval": {
                    "run": "none",
                    "golden_sha256": self.golden_sha,
                    "collection": "papers",
                },
            },
            questions=tuple(
                AnswerRecord(
                    id=qid,
                    type=QuestionType(GOLDEN_ROWS[n]["type"]),
                    evidence=EVIDENCE,
                    answer=text,
                    first_token_ms=1.0,
                    total_ms=2.0,
                    citation_check={"status": "unused"},
                )
                for n, (qid, text) in enumerate(ANSWERS.items())
            ),
        )
        save_gen_run(run, self.gen_runs / f"{name}.json")
        config = judge_config_sha256(DEFAULT_JUDGE_MODEL)
        save_judgements(
            Judgements(
                {"run": name, "judge_model": DEFAULT_JUDGE_MODEL},
                {
                    qid: JudgementRecord(
                        id=qid,
                        answer_sha256=answer_sha256(text),
                        config_sha256=config,
                        verdict=JudgeVerdict(
                            faithful=JUDGE_FAITHFUL[qid],
                            citations_correct=qid == "q002",
                            relevant=True,
                            says_not_covered=qid == "q003",
                            unsupported_claims=[],
                            reason="r",
                        ),
                    )
                    for qid, text in ANSWERS.items()
                },
            ),
            judgements_path(self.judgements, name, DEFAULT_JUDGE_MODEL),
        )

    def write_ratings(self, path: Path, run: str, faithful: dict[str, bool]) -> None:
        lines = [json.dumps({"meta": {"rater": "claude"}})]
        lines.extend(
            json.dumps(
                {
                    "run": run,
                    "id": qid,
                    "faithful": value,
                    "citations_correct": value,
                    "relevant": True,
                    "says_not_covered": False,
                }
            )
            for qid, value in faithful.items()
        )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    def options(self, *runs: str, **overrides: Any) -> SupportOptions:
        params: dict[str, Any] = {
            "runs": runs or ("run_a",),
            "golden_path": self.golden,
            "gen_runs_dir": self.gen_runs,
            "judgements_dir": self.judgements,
            "ratings_paths": (self.ratings,),
        }
        params.update(overrides)
        return SupportOptions(**params)

    async def measure(self, **overrides: Any) -> SupportReport:
        return await support_command(self.options(**overrides), self.services)

    def argv(self, *extra: str) -> list[str]:
        return [
            "support",
            *extra,
            "--golden",
            str(self.golden),
            "--gen-runs-dir",
            str(self.gen_runs),
            "--judgements-dir",
            str(self.judgements),
        ]

    def cli(self, *extra: str, ratings: tuple[Path, ...] | None = None) -> int:
        files = [str(p) for p in ratings or (self.ratings,)]
        return main(
            [*self.argv(*extra), "--ratings", *files],
            support_services=self.services,
            load_env=lambda: None,
        )


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    return Setup(tmp_path)


def by_id(run: RunMeasure) -> dict[str, AnswerMeasure]:
    return {a.id: a for a in run.answers}


def method(label: str) -> Any:
    return dict(METHODS)[label]


# ---------------------------------------------------------------------------
# Which sentences are read
# ---------------------------------------------------------------------------


async def test_the_real_nli_model_is_blocked_in_this_module() -> None:
    citation = grounding.Citation(title="t", authors=[], year=0, excerpt="x")

    with pytest.raises(SupportCheckError):
        await SupportChecker().check("A claim [1].", [citation])


@pytest.mark.parametrize(
    ("answer", "marked", "grouped", "other", "bare"),
    [
        ("A is so. B is so. C is so [1].", 1, 2, 0, 0),
        ("A is so [1]. B is so [2].", 2, 0, 0, 0),
        ("A is so [1]. B is so.", 1, 0, 1, 0),
        ("A is so [1]. B is so. C is so [2].", 2, 0, 1, 0),
        ("A is so. B is so.", 0, 0, 0, 2),
        ("A is so [1].\n\nB is so. C is so.", 1, 0, 0, 2),
        (NOT_COVERED_SENTENCE, 0, 0, 0, 0),
    ],
)
def test_marker_coverage_counts_each_kind_of_sentence(
    answer: str, marked: int, grouped: int, other: int, bare: int
) -> None:
    coverage = marker_coverage(check_citations(answer, 2))

    assert (
        coverage.marked,
        coverage.grouped,
        coverage.other_unmarked,
        coverage.no_marker_paragraph,
    ) == (marked, grouped, other, bare)
    assert coverage.sentences == marked + grouped + other + bare


def test_marker_coverage_counts_the_fixed_sentence_apart() -> None:
    coverage = marker_coverage(
        check_citations(f"A is so [1]. {NOT_COVERED_SENTENCE}", 1)
    )

    assert (coverage.sentences, coverage.not_covered) == (1, 1)


def test_spread_markers_copies_end_markers_only_in_grouped_paragraphs() -> None:
    answer = "A is so. B is so [1][2].\n\nC is so [1]. D is so."

    spread = check_citations(spread_grouped_markers(check_citations(answer, 2)), 2)

    assert [(s.claim, s.cited) for s in spread.sentences] == [
        ("A is so.", (1, 2)),
        ("B is so.", (1, 2)),
        ("C is so.", (1,)),
        ("D is so.", ()),
    ]


@pytest.mark.parametrize(
    ("supported", "entailment", "gap", "expected"),
    [
        (True, 0.50, 0.05, True),  # entailment on top
        (False, 0.43, 0.04, True),  # 0.47 neutral, 0.43 entailment, 0.10
        (False, 0.08, 0.04, False),  # 0.48 neutral, 0.44 contradiction, 0.08
    ],
)
def test_entailment_is_close_when_it_is_one_of_the_top_two(
    supported: bool, entailment: float, gap: float, expected: bool
) -> None:
    assert entailment_is_close(supported, entailment, gap) is expected


# ---------------------------------------------------------------------------
# The measurement
# ---------------------------------------------------------------------------


async def test_each_answer_gets_the_checker_and_rule_verdicts(setup: Setup) -> None:
    run = (await setup.measure()).runs[0]
    answers = by_id(run)

    assert {i: a.support.checked for i, a in answers.items()} == {
        "q001": 1,
        "q002": 2,
        "q003": 0,
        "q004": 0,
        "q005": 1,
    }
    assert {i: a.support.all_supported for i, a in answers.items()} == {
        "q001": True,  # only the marked sentence is read
        "q002": False,
        "q003": True,  # nothing checked counts as a pass
        "q004": True,
        "q005": True,
    }
    assert {i: a.citation_status for i, a in answers.items()} == {
        "q001": "ok",
        "q002": "ok",
        "q003": "not_covered",
        "q004": "no_markers",
        "q005": "ok",
    }
    assert [a.rule_pass for a in run.answers] == [True, True, True, False, True]
    assert answers["q001"].coverage.grouped == 1
    assert answers["q005"].coverage.other_unmarked == 1
    assert run.subset_of is None


async def test_the_spread_variant_reads_the_grouped_sentence_too(setup: Setup) -> None:
    answers = by_id((await setup.measure()).runs[0])

    assert answers["q001"].spread.checked == 2
    assert answers["q001"].spread.all_supported is False  # the Zebra sentence is read
    assert answers["q005"].spread.checked == 1  # not grouped: nothing is copied


async def test_the_premise_is_the_cited_chunk_text(setup: Setup) -> None:
    await setup.measure()

    assert (
        ALPHA_ONE,
        "The newt claim clearly fails.",
    ) in setup.nli.pairs
    assert (
        CHUNK_TEXT[("alpha", 0)],
        "The newt claim clearly fails.",
    ) not in setup.nli.pairs
    assert setup.qdrant.closed == 1


def test_the_copied_sentence_is_ordinary_and_has_no_source_numbers() -> None:
    assert copied_sentence(CHUNK_TEXT[("alpha", 0)]) == ALPHA_ZERO_COPY
    assert copied_sentence("Too short. [1] also this.") is None
    assert copied_sentence("word " * 60) is None


async def test_the_control_checks_a_copied_sentence_both_ways(setup: Setup) -> None:
    report = await setup.measure()

    control = report.control
    assert control is not None
    assert (control.chunks, control.tested) == (2, 2)
    # The second chunk is that one sentence, so the fake accepts it as a whole.
    assert (control.supported_in_chunk, control.supported_alone) == (1, 2)
    assert control.contradicted_in_chunk == 0
    assert (CHUNK_TEXT[("alpha", 0)], ALPHA_ZERO_COPY) in setup.nli.pairs
    assert (ALPHA_ZERO_COPY, ALPHA_ZERO_COPY) in setup.nli.pairs
    text = render_support(report)
    assert "Against its own chunk it accepted 1 of 2." in text
    assert "| only the copied sentence itself | 2 of 2 |" in text


async def test_times_are_per_answer_and_exclude_the_warm_up(setup: Setup) -> None:
    report = await setup.measure()
    answers = by_id(report.runs[0])

    assert report.load_seconds == pytest.approx(LOAD_SECONDS + SECONDS_PER_PAIR)
    # q001 cites two chunks, q002 one per sentence, q005 one; the others none.
    assert [a.support.pairs for a in answers.values()] == [2, 2, 0, 0, 1]
    assert [a.support.elapsed_ms for a in answers.values()] == pytest.approx(
        [200.0, 200.0, 0.0, 0.0, 100.0]
    )
    text = render_support(report)
    assert "| support check, answers with a checked sentence | 3 | 200.0 |" in text
    assert "| support check, all answers | 5 | 100.0 |" in text


async def test_kappa_compares_each_method_with_the_judge(setup: Setup) -> None:
    run = (await setup.measure()).runs[0]
    judge = dict(REFERENCES)["judge, faithful"]
    expected = [True, False, True, False, False]  # JUDGE_FAITHFUL in order

    support = compare_verdicts(run.answers, method("support check alone"), judge)
    rule = compare_verdicts(run.answers, method("citation rule alone"), judge)
    both = compare_verdicts(run.answers, method("rule and support check"), judge)

    assert support.kappa == cohen_kappa([True, False, True, True, True], expected)
    assert rule.kappa == cohen_kappa([True, True, True, False, True], expected)
    assert both.kappa == cohen_kappa([True, False, True, False, True], expected)
    assert (support.bad, support.caught, support.good, support.rejected) == (3, 1, 2, 0)
    assert (rule.bad, rule.caught) == (3, 1)
    assert (both.bad, both.caught) == (3, 2)


async def test_the_scale_row_says_no_to_every_answer_with_something_to_check(
    setup: Setup,
) -> None:
    run = (await setup.measure()).runs[0]
    scale = method("for scale: no to every answer with something to check")

    assert [scale(a) for a in run.answers] == [False, False, True, True, False]


async def test_agreement_can_leave_out_answers_with_nothing_checked(
    setup: Setup,
) -> None:
    run = (await setup.measure()).runs[0]
    checked = [a for a in run.answers if a.checked]

    found = compare_verdicts(
        checked, method("support check alone"), lambda a: a.judge_faithful
    )

    assert found.kappa.n == 3
    assert found.kappa == cohen_kappa([True, False, True], [True, False, False])


async def test_claude_agreement_uses_only_rated_answers(setup: Setup) -> None:
    run = (await setup.measure()).runs[0]
    claude = dict(REFERENCES)["Claude, faithful"]

    found = compare_verdicts(run.answers, method("support check alone"), claude)

    assert found.kappa.n == 2
    assert found.kappa.kappa is None  # Claude says no to both: constant rater
    assert (found.bad, found.caught) == (2, 1)
    assert "undefined (one rater gave the same answer" in render_support(
        SupportReport((run,), "m", "j", 1.0, "g", ("claude.jsonl",))
    )


async def test_close_calls_share_and_judge_agreement(setup: Setup) -> None:
    run = (await setup.measure()).runs[0]

    calls = close_calls(run.answers)

    assert (calls.close, calls.sentences_with_premise) == (1, 4)
    assert calls.share == pytest.approx(0.25)
    assert (calls.close_supported, calls.close_with_entailment) == (1, 1)
    assert [a.id for a in calls.with_close] == ["q001"]
    assert [a.id for a in calls.without_close] == ["q002", "q005"]
    assert [a.id for a in calls.single] == ["q001"]
    assert judge_agreement(calls.with_close) == (1, 1)
    assert judge_agreement(calls.without_close) == (1, 2)


async def test_very_short_checked_sentences_are_counted_apart(setup: Setup) -> None:
    report = await setup.measure()
    answers = by_id(report.runs[0])

    assert [s.words for s in answers["q002"].support.sentences] == [5, 5]
    assert [i for i, a in answers.items() if a.support.has_short] == ["q001", "q005"]
    text = render_support(report)
    assert "2 of 4 checked sentences have fewer than 4 words" in text
    assert "found 2 of them supported" in text
    assert "- Answers that hold such a sentence: q001, q005." in text
    assert "| holds a very short sentence | 2 | 1 of 2 |" in text
    assert "| only longer sentences | 1 | 1 of 1 |" in text


async def test_the_report_holds_ids_and_numbers_only(setup: Setup) -> None:
    text = render_support(await setup.measure(note="3 GB of memory free."))

    for word in SENTENCE_WORDS:
        assert word not in text
    assert NOT_COVERED_SENTENCE not in text
    assert "LLM-made, not human-verified" in text
    assert "## Run `run_a`" in text
    assert "3 GB of memory free." in text
    assert "The check read 4 of 7 sentences." in text
    assert "end of the paragraph: 1." in text
    assert "Over all 5 answers, counting nothing to check as a pass: 4." in text
    assert "| `no_markers` | 1 | 1 | 0 | 1 |" in text
    assert "| `not_covered` | 1 | 0 | 1 | 0 |" in text
    assert "1 of 4 checked sentences were close calls (25 %)" in text
    assert (
        'The others: "neutral" (the chunk neither implies nor denies it) 1, '
        '"contradiction" 0, no chunk to read 0.' in text
    )
    assert "Subset" not in text


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------


def test_cli_writes_one_report_for_several_runs(
    setup: Setup, capsys: pytest.CaptureFixture[str]
) -> None:
    setup.add_run("run_b")
    out = setup.tmp / "gen-support.md"

    code = setup.cli("--run", "run_a", "--run", "run_b", "--out", str(out))

    assert code == 0
    assert setup.qdrant.closed == 1  # one client for both runs, closed at the end
    text = out.read_text(encoding="utf-8")
    assert "## Run `run_a`" in text
    assert "## Run `run_b`" in text
    assert "# Support check measured" in capsys.readouterr().out
    assert setup.checkers == 1  # one model for both runs


def test_cli_says_when_only_some_questions_were_measured(setup: Setup) -> None:
    out = setup.tmp / "trial.md"

    code = setup.cli("--run", "run_a", "--questions", "q001,q003", "--out", str(out))

    assert code == 0
    text = out.read_text(encoding="utf-8")
    assert "Subset: `run_a` measured 2 of 5 answers." in text
    assert "Claude rated 1 of these answers" in text


def test_cli_fails_without_a_report_when_the_model_cannot_load(setup: Setup) -> None:
    def broken(model_name: str) -> NliModel:
        raise OSError("no model")

    setup.services.checker_factory = lambda: SupportChecker("x", loader=broken)
    out = setup.tmp / "gen-support.md"

    assert setup.cli("--run", "run_a", "--out", str(out)) == 1
    assert not out.exists()


@pytest.mark.parametrize(
    "extra",
    [
        ("--run", "no_such_run"),
        ("--run", "run_a", "--run", "run_a"),
        ("--run", "run_a", "--questions", "q999"),
    ],
)
def test_cli_refuses_bad_requests_before_the_model_loads(
    setup: Setup, extra: tuple[str, ...]
) -> None:
    assert setup.cli(*extra) == 1
    assert setup.checkers == 0


async def test_a_changed_answer_is_refused(setup: Setup) -> None:
    path = setup.gen_runs / "run_a.json"
    path.write_text(
        path.read_text(encoding="utf-8").replace("Yak claim", "Yak statement"),
        encoding="utf-8",
        newline="\n",
    )

    with pytest.raises(RunError, match="changed after it was judged"):
        await setup.measure()
    assert setup.checkers == 0


async def test_a_missing_chunk_is_refused(setup: Setup) -> None:
    setup.qdrant.points.pop()

    with pytest.raises(RunError, match="alpha:1"):
        await setup.measure()
    assert setup.checkers == 0


async def test_an_answer_rated_in_two_files_is_refused(setup: Setup) -> None:
    other = setup.tmp / "claude_occ.jsonl"
    setup.write_ratings(other, "run_a", {"q001": True})

    with pytest.raises(RunError, match="more than one ratings file"):
        await setup.measure(ratings_paths=(setup.ratings, other))


async def test_a_rating_for_an_unknown_answer_is_refused(setup: Setup) -> None:
    setup.write_ratings(setup.ratings, "run_a", {"q042": True})

    with pytest.raises(RunError, match="q042"):
        await setup.measure()


async def test_ratings_of_other_runs_are_ignored(setup: Setup) -> None:
    setup.write_ratings(setup.ratings, "another_run", {"q001": True})

    run = (await setup.measure()).runs[0]

    assert all(a.rating is None for a in run.answers)
    assert "Claude rated 0 of these answers" in render_support(
        SupportReport((run,), "m", "j", 1.0, "g", ("claude.jsonl",))
    )
