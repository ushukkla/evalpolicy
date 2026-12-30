"""Anytime-valid tests for bounded means (testing by betting).

Why this exists
---------------
A fixed-sample test is only valid if the sample size was chosen in advance. Real eval
pipelines look at partial results, stop when the number looks good, and top up when it
doesn't. Every extra look is another chance to pass by luck.

An *e-process* fixes that. Start with wealth 1 and bet against the null "the mean is at
most m" on every item. If the null is true, wealth is a nonnegative supermartingale, so
by Ville's inequality the chance it *ever* reaches ``1/alpha`` is at most ``alpha``. You
may look after every item, stop whenever you like, or add items later.

Construction
------------
Scores are rescaled to ``x in [0, 1]``. For a bet size ``c in (0, 1)`` the wealth is

    K_c(m) = prod_i (1 - c + c * x_i / m)

and the reported e-value is the average of ``K_c`` over a fixed grid of ``c`` (a mixture
of e-processes is an e-process). This is the betting construction of Waudby-Smith &
Ramdas (2024) with the grid mixture used for model-release style problems in
arXiv:2611.40028. Two properties matter for a gate:

* **Finite-sample.** No normal approximation, so it stays valid at the very small alphas
  that :mod:`evalpolicy.reuse` needs, where a t-test's tail cannot be trusted.
* **Order-free.** Bets are constant within each grid point, so the result depends on the
  set of items seen, not on the order a runner happened to log them in. Adaptive bets
  are a little sharper but would make a verdict depend on file ordering.

Assumption: items are run in an order unrelated to their scores (shuffle once, up front).
Running the easy items first breaks this test, like any other.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

# Bet sizes from timid (small effects, thousands of items) to bold (near-perfect scores).
# Few points on purpose: each one costs log(len) of evidence up front, while betting up to
# 1.5x too much or too little loses only a small part of the growth rate.
_GRID = np.array([0.02, 0.05, 0.11, 0.24, 0.5, 0.85])
_LOG_WEIGHT = -math.log(len(_GRID))
_TOL = 1e-9


def _log_e(xbar: np.ndarray, m: float, weight: np.ndarray | None = None) -> float:
    """log e-value against "mean <= m" for unit means ``xbar`` in [0, 1].

    ``weight`` in (0, 1] scales the bet per unit (used for clusters of unequal size).
    """
    if m <= 0.0:
        # "mean <= 0" is refuted by any positive score.
        return math.inf if np.any(xbar > 0) else 0.0
    if m >= 1.0:
        return 0.0  # always true: no evidence possible
    gain = xbar / m - 1.0
    if weight is not None:
        gain = gain * weight
    with np.errstate(divide="ignore"):
        logs = np.log1p(np.outer(_GRID, gain)).sum(axis=1) + _LOG_WEIGHT
    top = logs.max()
    return float(top + math.log(np.exp(logs - top).sum()))


class BettingTest:
    """e-values and a confidence sequence for the mean of scores bounded in ``bounds``."""

    def __init__(
        self,
        values: Sequence[float],
        clusters: Sequence[object] | None = None,
        *,
        bounds: tuple[float, float] = (0.0, 1.0),
    ):
        lo, hi = bounds
        if not hi > lo:
            raise ValueError("bounds must satisfy lo < hi")
        x = np.asarray(values, dtype=float)
        if len(x) == 0:
            raise ValueError("cannot test zero samples")
        if not np.all(np.isfinite(x)):
            raise ValueError("scores must be finite")
        if x.min() < lo - _TOL or x.max() > hi + _TOL:
            raise ValueError(
                f"scores in [{x.min():g}, {x.max():g}] fall outside the declared bounds [{lo:g}, {hi:g}]; "
                "set `bounds:` on the rule"
            )
        self.lo, self.hi = float(lo), float(hi)
        u = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
        self.weight: np.ndarray | None = None
        if clusters is not None and len(set(clusters)) < len(u):
            # One bet per cluster. Weighting by size keeps the target the per-item mean:
            # under the null, sum_{i in c}(x_i - m) has mean <= 0 for every cluster.
            keys = {c: i for i, c in enumerate(dict.fromkeys(clusters))}
            lab = np.fromiter((keys[c] for c in clusters), dtype=int, count=len(u))
            size = np.bincount(lab).astype(float)
            u = np.bincount(lab, weights=u) / size
            self.weight = size / size.max()
        self.u = u

    def _unit(self, null: float) -> float:
        return (null - self.lo) / (self.hi - self.lo)

    def log_e_greater(self, null: float) -> float:
        """Evidence for "mean > null" (log e-value against "mean <= null")."""
        return _log_e(self.u, self._unit(null), self.weight)

    def log_e_less(self, null: float) -> float:
        """Evidence for "mean < null" (log e-value against "mean >= null")."""
        return _log_e(1.0 - self.u, 1.0 - self._unit(null), self.weight)

    def interval(self, alpha: float) -> tuple[float, float]:
        """Confidence sequence: each side is wrong with probability <= alpha, at all times
        at once. ``lower >= v`` iff the test of "mean > v" rejects at alpha."""
        lo = _invert(self.u, alpha, self.weight)
        hi = 1.0 - _invert(1.0 - self.u, alpha, self.weight)
        span = self.hi - self.lo
        return self.lo + span * lo, self.lo + span * hi


def _invert(u: np.ndarray, alpha: float, weight: np.ndarray | None) -> float:
    """Largest m whose null "mean <= m" is rejected. log e is decreasing in m, so bisect."""
    target = math.log(1.0 / alpha)
    a, b = 0.0, float(u.mean())
    if b <= 0.0 or _log_e(u, 1e-12, weight) < target:
        return 0.0
    if _log_e(u, b, weight) >= target:  # pragma: no cover - guards float edge cases
        return b
    for _ in range(50):
        mid = (a + b) / 2
        if _log_e(u, mid, weight) >= target:
            a = mid
        else:
            b = mid
    return a


def p_from_log_e(log_e: float) -> float:
    """Valid p-value from an e-value (Markov): ``min(1, 1/e)``."""
    return 1.0 if log_e <= 0 else math.exp(-log_e)


def items_needed(effect: float, sd: float, alpha: float, z_power: float = 0.8416) -> int:
    """Items for the test to reach ``1/alpha`` with 80% power (normal approximation).

    Log-wealth drifts at ``g = effect^2 / (2 sd^2)`` per item with variance ``2g``; solve
    ``n g - z sqrt(2 g n) = log(1/alpha) + log(len(grid))`` for ``n``.
    """
    g = (effect / sd) ** 2 / 2
    target = math.log(1 / alpha) - _LOG_WEIGHT
    root = (z_power * math.sqrt(2) + math.sqrt(2 * z_power**2 + 4 * target)) / 2
    return math.ceil(root**2 / g)
