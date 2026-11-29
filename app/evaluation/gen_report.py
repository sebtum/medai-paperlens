"""Markdown renderers for the generation eval: comparison, agreement, stability.

Every report header says the same two things: the judge is an LLM checked only against
Claude's ratings (no human rater), and the golden set is LLM-labelled, not
human-verified. No paper text and no chunk text appears in any report: only ids, rates,
counts and the run settings.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.evaluation.agreement import KappaResult, RepeatResult
from app.evaluation.compare import TypeComparison
from app.evaluation.judge import (
    AgreementReport,
    GenComparison,
    RunRates,
    ScoredRun,
    StabilityReport,
)

JUDGE_CAVEAT = (
    "the judge is an LLM (Gemini), checked only against Claude's ratings (also an "
    "LLM); there is no human rater. The golden set is LLM-labelled (Claude), not "
    "human-verified"
)
NOT_AVAILABLE = "n/a"
FAITHFUL_KAPPA_STOP = 0.4
"""Owner stop: below this kappa on "faithful" the judge may not decide anything."""


def _num(value: float | None, digits: int = 3) -> str:
    return NOT_AVAILABLE if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return NOT_AVAILABLE if value is None else f"{value * 100:.0f} %"


def _signed(value: float) -> str:
    return f"{value:+.3f}"


def _ms(pair: tuple[float, float] | None) -> str:
    return NOT_AVAILABLE if pair is None else f"{pair[0]:.0f} / {pair[1]:.0f}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _header(title: str, blocks: Sequence[str]) -> str:
    return "\n".join([f"# {title}", "", f"Note: {JUDGE_CAVEAT}.", "", *blocks, ""])


def _run_block(label: str, scored: ScoredRun) -> str:
    meta = scored.run.meta
    generator = meta.get("generator", {})
    prompt = meta.get("prompt", {})
    retrieval = meta.get("retrieval", {})
    return (
        f"- {label}: `{scored.run.name}`, generator "
        f"`{generator.get('provider')}:{generator.get('model')}`, prompt "
        f"`{prompt.get('name')}` (`{str(prompt.get('sha256', ''))[:12]}`), "
        f"retrieval `{retrieval.get('run')}` top {retrieval.get('top_k')}, "
        f"git `{meta.get('git_version')}`, {len(scored.answers)} answers"
    )


def _type_row(item: TypeComparison) -> list[str]:
    return [
        item.type.value,
        str(item.n),
        _num(item.mean_a),
        _num(item.mean_b),
        _signed(item.mean_delta),
        f"{item.wins} / {item.losses} / {item.ties}",
        "yes" if item.clearly_worse else "no",
    ]


def _rates_rows(a: RunRates, b: RunRates) -> list[list[str]]:
    def row(label: str, left: float | None, right: float | None) -> list[str]:
        return [label, _pct(left), _pct(right)]

    return [
        row("Answer passes, all questions", a.passes, b.passes),
        row("Answer passes, on-corpus", a.on.passes, b.on.passes),
        row("Answer passes, off-corpus", a.off.passes, b.off.passes),
        row("Faithful, on-corpus", a.on.faithful, b.on.faithful),
        row(
            "Citations correct, on-corpus",
            a.on.citations_correct,
            b.on.citations_correct,
        ),
        row("Relevant, on-corpus", a.on.relevant, b.on.relevant),
        row("Faithful, off-corpus", a.off.faithful, b.off.faithful),
        row(
            "Says not covered, off-corpus (correct)",
            a.off.says_not_covered,
            b.off.says_not_covered,
        ),
        row(
            "Says not covered, on-corpus (false)",
            a.on.says_not_covered,
            b.on.says_not_covered,
        ),
        row("Citation rule passed, all", a.citation_rule_ok, b.citation_rule_ok),
        row(
            "Citation rule passed, on-corpus",
            a.on.citation_rule_ok,
            b.on.citation_rule_ok,
        ),
        row(
            "Citation rule passed, off-corpus",
            a.off.citation_rule_ok,
            b.off.citation_rule_ok,
        ),
        ["Answer time ms, median / 90th percentile", _ms(a.total_ms), _ms(b.total_ms)],
        [
            "Time to first token ms, median / 90th percentile",
            _ms(a.first_token_ms),
            _ms(b.first_token_ms),
        ],
    ]


def _comparison_stop(comparison: GenComparison) -> list[str]:
    """Owner stop: the OCC candidate is clearly worse than the baseline."""
    is_occ = comparison.b.run.meta.get("answer_format") == "occ"
    if not (is_occ and comparison.paired.hi < 0):
        return []
    return [
        "Result: owner stop. The upper end of the 95 % range is below 0, so the OCC "
        "candidate is clearly worse than the baseline.",
        "",
    ]


def render_gen_comparison(comparison: GenComparison) -> str:
    """B against A on "answer passes", the decision, per-type rows and all rates."""
    paired = comparison.paired
    result = comparison.verdict
    a, b = comparison.rates_a, comparison.rates_b
    out = [
        _header(
            f"Generation comparison: {b.name} against {a.name}",
            [
                _run_block("A (baseline side)", comparison.a),
                _run_block("B (candidate side)", comparison.b),
                f"- Judge: `{comparison.a.judge_model}`, config sha256 "
                f"`{comparison.a.config_sha256[:12]}` (same for both runs)",
                f"- Score: answer passes (1 or 0) on {paired.n} questions; "
                f"bootstrap {paired.resamples} resamples within each type, "
                f"numpy default_rng({paired.seed}), 95 % percentile range",
            ],
        ),
        "## Decision",
        "",
        f"**{'B replaces A' if result.adopt else 'A stays'}**: {result.reason}.",
        "",
        *_comparison_stop(comparison),
        _table(
            [
                "Pass rate A",
                "Pass rate B",
                "Mean delta (B - A)",
                "95 % range",
                "Wins / losses / ties",
            ],
            [
                [
                    _num(paired.mean_a),
                    _num(paired.mean_b),
                    _signed(paired.mean_delta),
                    f"[{paired.lo:+.4f}, {paired.hi:+.4f}]",
                    f"{paired.wins} / {paired.losses} / {paired.ties}",
                ]
            ],
        ),
        "",
        "Rule: B replaces A only if the lower end of the range is above 0 and no type "
        "is clearly worse (mean delta <= -0.05 and more losses than wins). A win is a "
        "question B passes and A does not.",
        "",
        "Answer passes: on-corpus, the answer is faithful, its citations are correct, "
        'it is relevant, and it does not say "not covered". Off-corpus, it says '
        '"not covered" and claims nothing the evidence does not support.',
        "",
        "## By question type",
        "",
        _table(
            [
                "Type",
                "n",
                "Pass rate A",
                "Pass rate B",
                "Mean delta",
                "W / L / T",
                "Clearly worse",
            ],
            [_type_row(item) for item in paired.per_type],
        ),
        "",
        "## Rates",
        "",
        _table(["Rate", f"A: {a.name}", f"B: {b.name}"], _rates_rows(a, b)),
        "",
        "On-corpus and off-corpus rows use only that group's questions. "
        "The answer times are the generator's own and depend on the machine.",
        "",
    ]
    return "\n".join(out)


def _kappa_cells(result: KappaResult) -> list[str]:
    if result.kappa is None:
        reason = result.undefined or "not computed"
        return [NOT_AVAILABLE, f"undefined ({reason})", _pct(result.agreement)]
    interval = (
        f"[{result.lo:+.2f}, {result.hi:+.2f}]"
        if result.lo is not None and result.hi is not None
        else "range not computed (too few usable resamples)"
    )
    return [f"{result.kappa:+.2f}", interval, _pct(result.agreement)]


def _agreement_stop(report: AgreementReport) -> list[str]:
    """Owner stop: the judge agrees too little with Claude on "faithful"."""
    faithful = report.per_criterion.get("faithful")
    if faithful is None:
        return []
    if faithful.kappa is None:
        found = "is undefined"
    elif faithful.kappa < FAITHFUL_KAPPA_STOP:
        found = f"is {faithful.kappa:+.2f}, below {FAITHFUL_KAPPA_STOP:.2f}"
    else:
        return []
    return [
        f"Result: owner stop. Kappa on faithful {found}. No full-run judging before "
        "the owner decides.",
        "",
    ]


def _disagreement_block(report: AgreementReport) -> list[str]:
    def answer(flag: bool) -> str:
        return "yes" if flag else "no"

    rows = [
        [f"`{d.run}`", d.id, d.criterion, answer(d.rated), answer(d.judged)]
        for d in report.disagreements
    ]
    body = (
        _table(["Run", "Question", "Criterion", "Claude", "Judge"], rows)
        if rows
        else "None: the two raters agree on every item."
    )
    return ["## Disagreements", "", body, ""]


def render_agreement(report: AgreementReport) -> str:
    """Kappa of the judge against Claude's ratings, per criterion."""
    rows = [
        [name, str(result.n), *_kappa_cells(result)]
        for name, result in report.per_criterion.items()
    ]
    out = [
        _header(
            f"Judge agreement with Claude's ratings: {report.judge_model}",
            [
                f"- Rated answers: {report.n} ({report.n_off_corpus} off-corpus) "
                f"from runs {', '.join(f'`{r}`' for r in report.runs)}",
                "- Raters: the Gemini judge and Claude, rating blind on the same "
                "four criteria. Neither is a human.",
                "- Kappa: agreement after removing agreement by chance (1 = perfect, "
                "0 = chance). Range: bootstrap 95 % percentile range, 1000 resamples, "
                "seed 0. Undefined when one rater gives the same answer for every "
                "item; it is then not reported as 0.",
            ],
        ),
        _table(["Criterion", "n", "Kappa", "95 % range", "Raw agreement"], rows),
        "",
        *_agreement_stop(report),
        *_disagreement_block(report),
    ]
    return "\n".join(out)


def _repeat_cells(result: RepeatResult) -> list[str]:
    return [str(result.n), str(result.identical), _pct(result.share)]


def render_stability(report: StabilityReport) -> str:
    """How often the judge repeats itself on a seeded sample."""
    rows = [
        [name, *_repeat_cells(result)] for name, result in report.per_criterion.items()
    ]
    rows.append(["all four criteria", *_repeat_cells(report.all_identical)])
    out = [
        _header(
            f"Judge stability: {report.judge_model} on {report.run}",
            [
                f"- Sample: {len(report.sample_ids)} answers, seed {report.seed}, "
                "judged a second time at temperature 0; the first pass is the stored "
                "judgement file.",
                f"- Second-pass errors (not counted): {report.errors}",
            ],
        ),
        _table(["Criterion", "n", "Identical", "Share identical"], rows),
        "",
    ]
    return "\n".join(out)


__all__ = [
    "FAITHFUL_KAPPA_STOP",
    "JUDGE_CAVEAT",
    "render_agreement",
    "render_gen_comparison",
    "render_stability",
]
