"""How wrong is a real judge, and does the ``judge`` rule fix the gate?

    python benchmarks/llm_judge/analyse.py runs/judge/scored.jsonl

Each model's judged tasks are the population, so its true pass rate is known. Every simulated
gate draws tasks from it with replacement and reveals the truth for ``--labels`` of them, the
way a person would. The decisions come from evalpolicy itself.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from evalpolicy.engine import evaluate
from evalpolicy.policy import Policy
from evalpolicy.schema import EvalRun, SampleResult


def rule(value, judge):
    r = {"id": "r", "eval": "e", "type": "threshold", "value": value}
    return Policy.model_validate(
        {"name": "p", "rules": [r | ({"judge": {"min_labels": 50}} if judge else {})]}
    )


def as_run(score, label=None):
    label = [None] * len(score) if label is None else label
    samples = [
        SampleResult(sample_id=str(i), score=s, label=y)
        for i, (s, y) in enumerate(zip(score, label, strict=True))
    ]
    return EvalRun(eval_id="e", metric="ok", samples=samples)


def gate_rates(truth, verdict, bar, labels, reps, rng):
    """Share of gates that pass: raw judge, labels alone, corrected judge."""
    n, hits = len(truth), np.zeros(3)
    raw, fixed = rule(bar, False), rule(bar, True)
    for _ in range(reps):
        ix = rng.integers(0, n, n)
        y, f = truth[ix], verdict[ix]
        lab = [None] * n
        picked = rng.permutation(n)[:labels]
        for i in picked:
            lab[i] = float(y[i])
        runs = (raw, as_run(f)), (raw, as_run(y[picked])), (fixed, as_run(f, lab))
        hits += [evaluate(p, [r]).verdict.value == "pass" for p, r in runs]
    return dict(zip(("raw_judge", "labels_only", "corrected"), (hits / reps).tolist(), strict=True))


def summarise(rows, labels, reps, seed=0):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for r in rows:
        groups[r["judge"], r["model"]].append(r)
    out = []
    for (judge, model), rs in groups.items():
        # No usable verdict counts as "fail", as a strict pipeline would treat it.
        y = np.array([r["truth"] for r in rs], float)
        f = np.array([r["verdict"] or 0 for r in rs], float)
        q = float(y.mean())
        out.append(
            {
                "judge": judge,
                "model": model,
                "tasks": len(rs),
                "no_verdict": sum(r["verdict"] is None for r in rs),
                "truncated": sum(r["truncated"] for r in rs),
                "true_pass_rate": q,
                "judge_pass_rate": float(f.mean()),
                "accepts_bad_answers": float(f[y == 0].mean()) if (y == 0).any() else None,
                "rejects_good_answers": float(1 - f[y == 1].mean()) if (y == 1).any() else None,
                "by_family": {
                    fam: {
                        "true": float(np.mean([r["truth"] for r in rs if r["family"] == fam])),
                        "judge": float(np.mean([r["verdict"] or 0 for r in rs if r["family"] == fam])),
                    }
                    for fam in sorted({r["family"] for r in rs})
                },
                "gate_at_true_rate": gate_rates(y, f, q, labels, reps, rng),
                "gate_10_points_below": gate_rates(y, f, q - 0.10, labels, reps, rng),
            }
        )
    return {"labels": labels, "gates_per_cell": reps, "results": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scored", type=Path)
    ap.add_argument("--labels", type=int, default=100)
    ap.add_argument("--reps", type=int, default=500)
    a = ap.parse_args()
    res = summarise([json.loads(x) for x in a.scored.read_text().splitlines()], a.labels, a.reps)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
