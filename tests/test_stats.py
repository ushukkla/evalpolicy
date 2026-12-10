import math

import numpy as np
import pytest

from evalpolicy.stats import estimate, holm, required_n


def test_wilson_matches_closed_form():
    x = [1] * 80 + [0] * 20
    e = estimate(x, alpha=0.05)
    assert e.method == "wilson"
    z, n, p = 1.6448536269514722, 100, 0.8
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    assert e.lo == pytest.approx(centre - half)
    assert e.hi == pytest.approx(centre + half)
    assert e.level == pytest.approx(0.9)


def test_wilson_does_not_collapse_at_perfect_score():
    e = estimate([1] * 20)
    assert e.hi == 1.0 and e.lo < 0.9  # Wald would claim [1, 1]


def test_lower_bound_is_the_one_sided_test():
    rng = np.random.default_rng(1)
    x = rng.normal(0.6, 0.2, 200)
    e = estimate(x, alpha=0.05)
    assert e.p_greater(e.lo) == pytest.approx(0.05, abs=1e-9)
    assert e.p_less(e.hi) == pytest.approx(0.05, abs=1e-9)


@pytest.mark.parametrize("p", [0.55, 0.9])
def test_wilson_one_sided_coverage(p):
    rng = np.random.default_rng(7)
    covered = 0
    reps = 3000
    for _ in range(reps):
        x = (rng.random(60) < p).astype(float)
        covered += estimate(x, alpha=0.05).lo <= p
    assert 0.93 <= covered / reps <= 0.975


def test_cluster_robust_se_restores_coverage():
    """Items that share a cluster are correlated. The naive SE under-covers badly;
    the cluster-robust SE gets back to nominal. This is the bug most eval gates have."""
    rng = np.random.default_rng(3)
    reps, C, k, true_mean = 1500, 40, 10, 0.5
    naive = robust = 0
    for _ in range(reps):
        cluster_effect = np.repeat(rng.normal(0, 0.25, C), k)
        x = true_mean + cluster_effect + rng.normal(0, 0.1, C * k)
        labels = np.repeat(np.arange(C), k)
        naive += estimate(x, alpha=0.05).lo <= true_mean
        robust += estimate(x, labels.tolist(), alpha=0.05).lo <= true_mean
    assert naive / reps < 0.80
    assert 0.92 <= robust / reps <= 0.98


def test_bootstrap_agrees_with_t_on_large_samples():
    rng = np.random.default_rng(5)
    x = rng.normal(0.3, 1.0, 2000)
    t = estimate(x, method="t")
    b = estimate(x, method="bootstrap", n_boot=4000)
    assert b.lo == pytest.approx(t.lo, abs=0.01)
    assert b.p_greater(0.25) == pytest.approx(t.p_greater(0.25), abs=0.02)


def test_degenerate_ties():
    e = estimate([0.0] * 50, method="t")
    assert e.p_greater(0.0, inclusive=True) == 0.0
    assert e.p_greater(0.0) == 1.0
    assert e.p_less(0.0) == 1.0


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_required_n():
    assert required_n(effect=0.05, sd=0.5) == 619


def test_n_needed_shrinks_with_effect():
    e = estimate([1] * 70 + [0] * 30)
    assert e.n_needed(0.65, 0.05) < e.n_needed(0.68, 0.05)
