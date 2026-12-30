"""Correct LLM-judge bias with a small random sample of human labels.

A judge's score is not the truth, and no number of judged items averages its bias away: a
lenient judge on 10,000 items is a very precise wrong answer. A gate on raw judge scores
therefore has *no* false-pass guarantee.

What we do instead
------------------
Score every item with the judge ``f``. Have a human label a random subset (``label`` ``y``,
sampled with known probability ``pi``). Replace each item's score by the pseudo-outcome

    psi_i = lam * f_i + rbar + (xi_i / pi_i) * (y_i - lam * f_i - rbar)

where ``xi_i`` says whether item ``i`` was labelled and ``rbar`` is the mean labelled
residual. Its mean estimates the mean *human* score whatever the judge's errors look like;
a better judge only makes it more precise. This is prediction-powered inference
(Angelopoulos et al., 2023) with power tuning (``lam``, PPI++), written per item so that
clustering, slicing, pairing and Holm all work on it unchanged. A useless judge gets
``lam ~ 0`` and costs nothing but the judge calls.

Why labels must come from *this* model's outputs: judges are systematically more lenient
towards more capable models (arXiv:2609.12002), so error rates measured on last quarter's
model do not transfer to the candidate.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

_FOLDS = 5


@dataclass(frozen=True)
class Corrected:
    psi: np.ndarray  # one pseudo-outcome per item
    labelled: np.ndarray  # bool mask
    lam: float  # weight the judge earned (0 = ignored, 1 = fully trusted)
    judge_mean: float  # what a naive gate would have used
    bias: float  # estimated judge mean minus human mean
    agreement: float | None  # share of labelled items where judge == human (0/1 data only)
    span: float  # score range, for the rare-disagreement guard


def correct(
    judge: Sequence[float],
    labels: Sequence[float | None],
    probs: Sequence[float | None] | None = None,
) -> Corrected:
    f = np.asarray(judge, dtype=float)
    y = np.array([np.nan if v is None else float(v) for v in labels])
    xi = ~np.isnan(y)
    n, N = int(xi.sum()), len(f)
    if n < 2:
        raise ValueError(f"need at least 2 human labels, got {n}")
    given = [None] * N if probs is None else list(probs)
    if all(p is None for p in given):
        pi = np.full(N, n / N)  # simple random sample
    elif any(p is None for p in given):
        raise ValueError("label_prob is set on some items but not all")
    else:
        pi = np.array(given, dtype=float)
        if np.any(pi <= 0) or np.any(pi > 1):
            raise ValueError("label_prob must be in (0, 1]")

    # Cross-fit the slope: an item's own label never tunes the weight applied to it.
    folds = np.zeros(N, dtype=int)
    folds[np.flatnonzero(xi)] = np.arange(n) % _FOLDS
    unl = np.flatnonzero(~xi)
    folds[unl] = np.arange(len(unl)) % _FOLDS
    w = np.where(xi, 1.0 / pi, 0.0)
    lam = np.empty(N)
    for k in range(_FOLDS):
        fit = xi & (folds != k)
        lam[folds == k] = _slope(f[fit], y[fit], (w * (1.0 / pi - 1.0 + 1e-9))[fit])

    r = np.where(xi, y, 0.0) - lam * f
    rbar = float(np.sum(w * np.where(xi, r, 0.0)) / np.sum(w))
    psi = lam * f + rbar + np.where(xi, w * (r - rbar), 0.0)

    fl, yl = f[xi], y[xi]
    binary = bool(np.all((fl == 0) | (fl == 1)) and np.all((yl == 0) | (yl == 1)))
    lo, hi = min(f.min(), yl.min()), max(f.max(), yl.max())
    return Corrected(
        psi=psi,
        labelled=xi,
        lam=float(lam.mean()),
        judge_mean=float(f.mean()),
        bias=float(f.mean() - psi.mean()),
        agreement=float(np.average(fl == yl, weights=w[xi])) if binary else None,
        span=float(max(hi - lo, 1.0 if binary else 0.0)),
    )


def _slope(f: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    if len(f) < 2 or w.sum() <= 0:
        return 0.0
    fc, yc = f - np.average(f, weights=w), y - np.average(y, weights=w)
    var = float(np.sum(w * fc * fc))
    return float(np.clip(np.sum(w * fc * yc) / var, 0.0, 1.0)) if var > 1e-12 else 0.0


def guard_variance(n_labels: int, n_items: int, span: float) -> float:
    """Extra variance for judge errors that a small label sample would not have shown.

    If 60 labels all agree with the judge, the plug-in variance of the correction is zero,
    yet a 3% error rate would produce that sample one time in six. Adding two pseudo
    disagreements (the Agresti-Coull idea) keeps the interval honest there and fades as
    ``1/n^2``. With every item labelled nothing is unseen and the term vanishes.
    """
    return 2.0 * span**2 / n_labels**2 * (1.0 - n_labels / n_items)


# ------------------------------------------------------------------ choosing what to label


def plan_labels(
    ids: Sequence[str],
    budget: int,
    *,
    uncertainty: Sequence[float] | None = None,
    seed: str = "0",
    mix: float = 0.5,
) -> list[tuple[str, float]]:
    """Pick items for humans to label. Returns ``(sample_id, label_prob)`` pairs.

    ``uncertainty`` (any nonnegative number per item, e.g. 1 - judge confidence) steers
    labels towards items the judge is unsure about; ``mix`` keeps a uniform share so every
    item can be drawn and no weight explodes (active statistical inference, Zrnic & Candes
    2024). Selection is a deterministic hash of ``seed`` and the item id: anyone can
    recompute it, and nobody can quietly redraw until the sample looks friendly.
    """
    N = len(ids)
    if not 0 < budget <= N:
        raise ValueError(f"budget must be between 1 and {N}")
    if len(set(ids)) != N:
        raise ValueError("sample ids must be unique")
    rate = budget / N
    if uncertainty is None:
        order = sorted(ids, key=lambda i: _unit_hash(seed, i))
        return [(i, rate) for i in order[:budget]]
    u = np.asarray(uncertainty, dtype=float)
    if np.any(u < 0) or not np.all(np.isfinite(u)):
        raise ValueError("uncertainty must be finite and nonnegative")
    share = u / u.mean() if u.mean() > 0 else np.ones(N)
    pi = np.minimum(rate * (mix + (1 - mix) * share), 1.0)
    for _ in range(20):  # hand probability lost to the cap back to the other items
        free = pi < 1.0
        gap = budget - pi.sum()
        if gap < 1e-9 or not free.any():
            break
        pi[free] = np.minimum(pi[free] * (1 + gap / pi[free].sum()), 1.0)
    return [(i, float(p)) for i, p in zip(ids, pi, strict=True) if _unit_hash(seed, i) < p]


def _unit_hash(seed: str, item: Any) -> float:
    h = hashlib.sha256(f"{seed}\x1f{item}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64
