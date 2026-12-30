"""Statistics for eval gates.

Design choices (each one is a place where naive eval gates go wrong):

* **Per-item, not per-epoch.** Epochs are averaged per item before anything else
  (see ``EvalRun.collapse_epochs``). Epochs of one item are correlated; counting
  them as independent shrinks the error bar for free.
* **Cluster-robust standard errors.** Items often come in groups (several questions
  per document, several turns per conversation). Independence fails inside a
  group, so the SE is computed over clusters, with ``C - 1`` degrees of freedom.
* **Wilson score intervals** for plain pass/fail data. The Wald interval collapses
  to zero width at 0% or 100% accuracy and is badly overconfident on small sets.
  Judge-corrected pass rates use the same interval at their effective sample size,
  because a judge that earns no weight leaves exactly this problem behind.
* **One-sided tests, reported as 1 - 2*alpha intervals.** A gate asks a one-sided
  question ("is the metric at least X?"). The reported interval is the one whose
  bound is exactly the test: ``lower bound >= X`` iff the pass test rejects.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy import stats as sps

from .evalues import BettingTest, items_needed, p_from_log_e

Method = Literal["auto", "wilson", "t", "bootstrap", "anytime"]

_NORMAL = sps.norm


@dataclass(frozen=True)
class Estimate:
    mean: float
    se: float
    lo: float
    hi: float
    n: int
    n_clusters: int
    method: str
    level: float
    sd: float
    design_effect: float = 1.0
    df: int | None = None  # t degrees of freedom, when not n_clusters - 1
    n_eff: float | None = None  # judge-corrected rates: size of an equally precise plain sample
    _boot: np.ndarray | None = field(default=None, repr=False, compare=False)
    _bet: BettingTest | None = field(default=None, repr=False, compare=False)

    # ---- one-sided p-values -------------------------------------------------
    def p_greater(self, null: float, inclusive: bool = False) -> float:
        """p-value for H1: mean > null.

        ``inclusive`` only matters when there is no sampling variance (e.g. a
        perfect score against a threshold of 1.0): then a tie counts as a success.
        Pass tests use inclusive=True, fail tests the strict default.
        """
        return self._p(null, greater=True, inclusive=inclusive)

    def p_less(self, null: float, inclusive: bool = False) -> float:
        """p-value for H1: mean < null (see ``p_greater`` for ``inclusive``)."""
        return self._p(null, greater=False, inclusive=inclusive)

    def _p(self, null: float, greater: bool, inclusive: bool) -> float:
        if self._bet is not None:
            return p_from_log_e(self._bet.log_e_greater(null) if greater else self._bet.log_e_less(null))
        if self.n_eff is not None:
            if null <= 0.0 or null >= 1.0:  # a sample of labels can't prove "never" or "always"
                beyond = null < 0.0 if greater else null > 1.0
                return 0.0 if beyond or (inclusive and null == (0.0 if greater else 1.0)) else 1.0
            z = (_inside(self.mean, self.df + 1) - null) / math.sqrt(null * (1 - null) / self.n_eff)
            return float(sps.t.sf(z, self.df) if greater else sps.t.cdf(z, self.df))
        if self.method == "wilson":
            if null <= 0.0 or null >= 1.0:
                return _degenerate(self.mean, null, greater, inclusive)
            z = (self.mean - null) / math.sqrt(null * (1 - null) / self.n)
            return float(_NORMAL.sf(z) if greater else _NORMAL.cdf(z))
        if self.se == 0.0 or not math.isfinite(self.se):
            return _degenerate(self.mean, null, greater, inclusive)
        if self.method == "bootstrap" and self._boot is not None:
            b = self._boot
            gap = self.mean - null
            hits = np.sum(b - self.mean >= gap) if greater else np.sum(b - self.mean <= gap)
            return float((1 + hits) / (len(b) + 1))
        t = (self.mean - null) / self.se
        df = self.df if self.df is not None else max(self.n_clusters - 1, 1)
        return float(sps.t.sf(t, df) if greater else sps.t.cdf(t, df))

    # ---- planning -----------------------------------------------------------
    def n_needed(self, null: float, alpha: float, power: float = 0.8) -> int | None:
        """Approximate item count needed to resolve the test against ``null``,
        assuming the current point estimate and spread are the truth."""
        effect = abs(self.mean - null)
        sd = self.sd
        if self.method == "wilson" and self.mean in (0.0, 1.0) and 0.0 < null < 1.0:
            # All-pass (or all-fail) runs: the Wilson bound itself is what limits us.
            # n/(n+z^2) >= null  <=>  n >= null*z^2/(1-null)  (mirrored for all-fail).
            z2 = float(_NORMAL.ppf(1 - alpha)) ** 2
            q = null if self.mean == 1.0 else 1.0 - null
            return int(math.ceil(q * z2 / (1.0 - q)))
        if self.method == "wilson":
            sd = math.sqrt(max(self.mean * (1 - self.mean), 1e-12))
        if effect == 0 or sd == 0:
            return None
        if self.method == "anytime":
            return math.ceil(self.design_effect * items_needed(effect, sd, alpha))
        return required_n(effect=effect, sd=sd, alpha=alpha, power=power, design_effect=self.design_effect)


def _degenerate(mean: float, null: float, greater: bool, inclusive: bool) -> float:
    # No sampling variance to speak of: compare directly.
    if greater:
        hit = mean >= null if inclusive else mean > null
    else:
        hit = mean <= null if inclusive else mean < null
    return 0.0 if hit else 1.0


def _inside(mean: float, n: int) -> float:
    """Pull a corrected pass rate at or beyond 0 or 1 half an observation inside."""
    return min(max(mean, 0.5 / n), 1 - 0.5 / n)


def _wilson(mean: float, n: float, z: float) -> tuple[float, float]:
    denom = 1 + z * z / n
    centre = (mean + z * z / (2 * n)) / denom
    half = z * math.sqrt(mean * (1 - mean) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _is_binary(x: np.ndarray) -> bool:
    return bool(np.all((x == 0.0) | (x == 1.0)))


def estimate(
    values: Sequence[float],
    clusters: Sequence[object] | None = None,
    *,
    alpha: float = 0.05,
    method: Method = "auto",
    allow_wilson: bool = True,
    n_boot: int = 10_000,
    seed: int = 0,
    bounds: tuple[float, float] = (0.0, 1.0),
    extra_variance: float = 0.0,
    df: int | None = None,
    pass_rate: bool = False,
) -> Estimate:
    """Estimate a mean with a one-sided-consistent (1 - 2*alpha) interval.

    ``bounds`` is used by ``method="anytime"`` only. ``extra_variance`` (added to the squared
    SE) and ``df`` are for the t method, when the values are judge-corrected pseudo-outcomes
    whose precision is limited by the number of human labels. ``pass_rate`` says that those
    values estimate the mean of 0/1 labels, which gets a Wilson interval at ``n_eff``.
    """
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n == 0:
        raise ValueError("cannot estimate from zero samples")
    if not np.all(np.isfinite(x)):
        raise ValueError("scores must be finite")
    level = 1 - 2 * alpha
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else 0.0

    if clusters is not None and len(clusters) != n:
        raise ValueError("clusters must align with values")
    clustered = clusters is not None and len(set(clusters)) < n

    if method == "auto":
        method = "wilson" if (allow_wilson and not clustered and _is_binary(x)) else "t"
    if method == "wilson" and (clustered or not _is_binary(x)):
        raise ValueError("wilson requires unclustered 0/1 scores")

    if method == "wilson":
        lo, hi = _wilson(mean, n, float(_NORMAL.ppf(1 - alpha)))
        return Estimate(mean, math.sqrt(mean * (1 - mean) / n), lo, hi, n, n, "wilson", level, sd)

    labels, sums, counts = _cluster_arrays(x, clusters)
    C = len(sums)

    if method == "t":
        if C < 2:
            return Estimate(mean, float("inf"), -math.inf, math.inf, n, C, "t", level, sd)
        resid_sums = sums - counts * mean
        se = math.sqrt(C / (C - 1) * float(np.sum(resid_sums**2))) / n
        deff = (se * se) / (sd * sd / n) if sd > 0 else 1.0
        se = math.sqrt(se * se + extra_variance)
        q = float(sps.t.ppf(1 - alpha, C - 1 if df is None else df))
        if pass_rate:
            df = C - 1 if df is None else df
            m = _inside(mean, df + 1)
            n_eff = m * (1 - m) / se**2 if se > 0 else df + 1
            lo, hi = _wilson(m, n_eff, q)
            return Estimate(mean, se, lo, hi, n, C, "wilson", level, sd, deff, df=df, n_eff=n_eff)
        return Estimate(mean, se, mean - q * se, mean + q * se, n, C, "t", level, sd, deff, df=df)

    if method == "anytime":
        bet = BettingTest(x, clusters, bounds=bounds)
        lo, hi = bet.interval(alpha)
        resid = sums - counts * mean
        se = math.sqrt(C / (C - 1) * float(np.sum(resid**2))) / n if C > 1 else float("inf")
        deff = (se * se) / (sd * sd / n) if sd > 0 and C > 1 else 1.0
        return Estimate(mean, se, lo, hi, n, C, "anytime", level, sd, deff, _bet=bet)

    if method == "bootstrap":
        rng = np.random.default_rng(seed)
        boot = np.empty(n_boot)
        chunk = max(1, min(n_boot, 2_000_000 // max(C, 1)))
        for start in range(0, n_boot, chunk):
            stop = min(start + chunk, n_boot)
            idx = rng.integers(0, C, size=(stop - start, C))
            boot[start:stop] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
        se = float(boot.std(ddof=1))
        lo, hi = np.quantile(boot, [alpha, 1 - alpha])
        deff = (se * se) / (sd * sd / n) if sd > 0 else 1.0
        return Estimate(mean, se, float(lo), float(hi), n, C, "bootstrap", level, sd, deff, _boot=boot)

    raise ValueError(f"unknown method {method!r}")


def _cluster_arrays(x: np.ndarray, clusters: Sequence[object] | None):
    if clusters is None:
        return np.arange(len(x)), x.copy(), np.ones(len(x))
    keys = {c: i for i, c in enumerate(dict.fromkeys(clusters))}
    labels = np.fromiter((keys[c] for c in clusters), dtype=int, count=len(x))
    sums = np.bincount(labels, weights=x)
    counts = np.bincount(labels).astype(float)
    return labels, sums, counts


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (controls family-wise error)."""
    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def required_n(
    *, effect: float, sd: float, alpha: float = 0.05, power: float = 0.8, design_effect: float = 1.0
) -> int:
    """Items needed for a one-sided test to detect ``effect`` with given power."""
    if effect <= 0 or sd <= 0:
        raise ValueError("effect and sd must be positive")
    z = _NORMAL.ppf(1 - alpha) + _NORMAL.ppf(power)
    return int(math.ceil(design_effect * (z * sd / effect) ** 2))
