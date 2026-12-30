"""False-pass rate of the judge-corrected gate at the bar, on simulated judges (no model data).

    python benchmarks/llm_judge/interval_check.py     # ~1 min on 4 cores

Compares the interval evalpolicy 0.2.0 used (t) with the current one (Wilson).
"""

import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from evalpolicy.judge import correct, guard_variance
from evalpolicy.stats import estimate

# name: (share of good answers accepted, share of bad answers accepted)
JUDGES = {
    "useless": (0.5, 0.5),
    "lenient": (1.0, 0.5),
    "harsh": (0.7, 0.0),
    "good": (0.98, 0.05),
    "superb": (0.998, 0.02),
}
GRID = list(itertools.product((0.5, 0.8, 0.9, 0.96, 0.98), JUDGES, (50, 100, 300), (1000, 5000)))


def cell(job):
    (bar, judge, labels, items), seed = job
    rng = np.random.default_rng([11, seed])
    accept_good, accept_bad = JUDGES[judge]
    reps = 1000
    hits = np.zeros(2)
    for _ in range(reps):
        y = (rng.random(items) < bar).astype(float)
        f = (rng.random(items) < np.where(y == 1, accept_good, accept_bad)).astype(float)
        lab = [None] * items
        for i in rng.permutation(items)[:labels]:
            lab[i] = y[i]
        psi = correct(f, lab).psi
        extra = guard_variance(labels, items, 1)
        hits += [
            estimate(psi, method="t", extra_variance=extra, df=labels - 1, pass_rate=w).lo >= bar
            for w in (False, True)
        ]
    return hits / reps


def main():
    with ProcessPoolExecutor() as pool:
        rates = np.array(list(pool.map(cell, zip(GRID, range(len(GRID)), strict=True))))
    worst = rates.argmax(axis=0)
    print(
        json.dumps(
            {
                "cells": len(GRID),
                "target": 0.05,
                "worst_false_pass": dict(zip(("t", "wilson"), rates.max(axis=0).tolist(), strict=True)),
                "worst_cell": {k: GRID[w] for k, w in zip(("t", "wilson"), worst, strict=True)},
                "cells_above_6.5_percent": dict(
                    zip(("t", "wilson"), (rates > 0.065).sum(axis=0).tolist(), strict=True)
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
