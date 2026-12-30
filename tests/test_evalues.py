import math

import numpy as np
import pytest

from evalpolicy.evalues import _GRID, BettingTest
from evalpolicy.stats import estimate


def _ever(x, m, alpha=0.05):
    """Share of runs whose wealth against "mean <= m" ever crosses 1/alpha."""
    logs = [np.log1p(c * (x / m - 1)).cumsum(1) - math.log(len(_GRID)) for c in _GRID]
    return (np.logaddexp.reduce(logs) >= math.log(1 / alpha)).any(axis=1).mean()


@pytest.mark.parametrize("p", [0.5, 0.9, 0.98])
def test_looking_after_every_item_keeps_the_false_pass_rate(p):
    x = (np.random.default_rng(1).random((1000, 600)) < p).astype(float)
    assert _ever(x, p) <= 0.05


def test_a_t_test_does_not_survive_peeking():
    x = (np.random.default_rng(1).random((1000, 600)) < 0.5).astype(float)
    n = np.arange(1, 601)
    mean = x.cumsum(1) / n
    t = (mean - 0.5) / np.sqrt(np.maximum(mean * (1 - mean), 1e-9) / n)
    assert (t[:, 29:] > 1.645).any(axis=1).mean() > 0.2


def test_final_wealth_matches_the_sequential_definition():
    x = (np.random.default_rng(2).random(200) < 0.9).astype(float)
    direct = np.logaddexp.reduce([np.log1p(c * (x / 0.8 - 1)).sum() for c in _GRID]) - math.log(len(_GRID))
    assert BettingTest(x).log_e_greater(0.8) == pytest.approx(direct)


def test_interval_bound_is_exactly_the_test():
    e = estimate((np.random.default_rng(3).random(400) < 0.93).astype(float), method="anytime")
    assert e.lo < e.mean < e.hi
    assert e.p_greater(e.lo - 1e-6) <= 0.05 < e.p_greater(e.lo + 1e-6)
    assert e.p_less(e.hi + 1e-6) <= 0.05 < e.p_less(e.hi - 1e-6)


def test_order_of_items_does_not_matter():
    x = (np.random.default_rng(4).random(300) < 0.9).astype(float)
    assert BettingTest(x).log_e_greater(0.8) == pytest.approx(BettingTest(np.sort(x)).log_e_greater(0.8))


def test_duplicating_items_inside_clusters_adds_no_evidence():
    x = (np.random.default_rng(5).random(200) < 0.9).astype(float)
    rep, cl = np.repeat(x, 5), np.repeat(np.arange(200), 5)
    assert BettingTest(rep, cl).log_e_greater(0.8) == pytest.approx(BettingTest(x).log_e_greater(0.8))
    assert BettingTest(rep).log_e_greater(0.8) > 2 * BettingTest(x).log_e_greater(0.8)


def test_unequal_clusters_keep_the_false_pass_rate():
    rng = np.random.default_rng(6)
    sizes = np.tile([1, 2, 8], 40)
    cl = np.repeat(np.arange(len(sizes)), sizes)
    hits = 0
    for _ in range(400):
        x = np.repeat((rng.random(len(sizes)) < 0.8).astype(float), sizes)
        hits += BettingTest(x, cl).log_e_greater(0.8) >= math.log(20)
    assert hits / 400 <= 0.05


def test_paired_differences_use_their_own_bounds():
    d = np.random.default_rng(7).choice([-1.0, 0.0, 1.0], p=[0.05, 0.85, 0.10], size=2000)
    b = BettingTest(d, bounds=(-1, 1))
    assert b.log_e_greater(-0.02) > math.log(20)
    lo, hi = b.interval(0.05)
    assert -0.02 < lo < d.mean() < hi


def test_scores_outside_bounds_are_refused():
    with pytest.raises(ValueError, match="bounds"):
        BettingTest([0.5, 4.0])


def test_degenerate_nulls():
    b = BettingTest([1.0] * 50)
    assert b.log_e_greater(1.0) == 0.0  # "mean <= 1" can never be refuted
    assert b.log_e_greater(0.0) == math.inf
    assert BettingTest([0.0] * 50).interval(0.05)[0] == 0.0


def test_planned_item_count_is_about_right():
    rng = np.random.default_rng(8)

    def deltas(n):
        return rng.choice([-1.0, 0.0, 1.0], p=[0.09, 0.82, 0.09], size=n)

    n = estimate(deltas(20_000), method="anytime", bounds=(-1, 1)).n_needed(-0.05, 0.05)
    power = np.mean(
        [BettingTest(deltas(n), bounds=(-1, 1)).log_e_greater(-0.05) >= math.log(20) for _ in range(300)]
    )
    assert 0.7 < power < 0.95
