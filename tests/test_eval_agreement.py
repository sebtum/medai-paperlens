"""Tests for Cohen's kappa and the repeat agreement (app.evaluation.agreement).

Pure functions, no files and no network.
"""

import pytest

from app.evaluation.agreement import cohen_kappa, repeat_agreement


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
