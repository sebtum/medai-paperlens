"""Agreement between two raters on yes/no criteria (Phase 11, T6).

Used to check the Gemini judge against Claude's blind ratings, and to measure how often
the judge repeats itself. Pure functions, no network.

Cohen's kappa is the agreement of two raters after removing the agreement expected by
chance: 1 is perfect, 0 is chance level, below 0 is worse than chance. It is undefined
when one rater gives the same answer for every item (there is nothing to compare), and
then it is reported as undefined, never as 0. The raw agreement (share of identical
answers) is always reported next to it.

The range is a bootstrap 95 % percentile range: items are resampled with replacement
(1000 resamples, `numpy.random.default_rng(0)`). A resample in which one rater is
constant has no kappa and is skipped; the count of usable resamples is reported.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

DEFAULT_RESAMPLES = 1000
DEFAULT_SEED = 0
CI_LEVELS = (2.5, 97.5)
MIN_USABLE_SHARE = 0.5
"""A range needs at least this share of usable resamples, else it is not reported."""


@dataclass(frozen=True)
class KappaResult:
    """Agreement of two raters on one yes/no criterion.

    `kappa` is `None` when undefined (one rater constant, or no items); `undefined`
    then says why. `lo` and `hi` are `None` when kappa is undefined or too few
    resamples were usable.
    """

    n: int
    agreement: float | None
    kappa: float | None
    lo: float | None
    hi: float | None
    usable_resamples: int
    undefined: str | None = None


def _kappas(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Kappa per row of two boolean matrices; NaN where a rater is constant."""
    po = (a == b).mean(axis=1)
    pa, pb = a.mean(axis=1), b.mean(axis=1)
    pe = pa * pb + (1 - pa) * (1 - pb)
    constant = (pa == 0) | (pa == 1) | (pb == 0) | (pb == 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = (po - pe) / (1 - pe)
    return np.where(constant, np.nan, kappa)


def cohen_kappa(
    a: Sequence[bool],
    b: Sequence[bool],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> KappaResult:
    """Cohen's kappa for two yes/no raters, with a bootstrap 95 % range."""
    if len(a) != len(b):
        raise ValueError(f"raters must rate the same items ({len(a)} != {len(b)})")
    n = len(a)
    if n == 0:
        return KappaResult(0, None, None, None, None, 0, "no items")
    first = np.asarray(a, dtype=bool)
    second = np.asarray(b, dtype=bool)
    agreement = float((first == second).mean())
    point = float(_kappas(first[None, :], second[None, :])[0])
    if np.isnan(point):
        which = (
            "both raters"
            if first.min() == first.max() and second.min() == second.max()
            else "one rater"
        )
        return KappaResult(
            n,
            agreement,
            None,
            None,
            None,
            0,
            f"{which} gave the same answer for every item",
        )
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(resamples, n))
    boot = _kappas(first[indices], second[indices])
    usable = boot[~np.isnan(boot)]
    if len(usable) < MIN_USABLE_SHARE * resamples:
        return KappaResult(n, agreement, point, None, None, len(usable))
    lo, hi = np.percentile(usable, CI_LEVELS)
    return KappaResult(n, agreement, point, float(lo), float(hi), len(usable))


@dataclass(frozen=True)
class RepeatResult:
    """Share of identical answers between two passes of the same rater."""

    n: int
    identical: int

    @property
    def share(self) -> float | None:
        return self.identical / self.n if self.n else None


def repeat_agreement(a: Sequence[bool], b: Sequence[bool]) -> RepeatResult:
    """How many of the paired answers are the same (used for the stability check)."""
    if len(a) != len(b):
        raise ValueError(f"passes must cover the same items ({len(a)} != {len(b)})")
    return RepeatResult(len(a), sum(x == y for x, y in zip(a, b, strict=True)))


__all__ = [
    "KappaResult",
    "RepeatResult",
    "cohen_kappa",
    "repeat_agreement",
]
