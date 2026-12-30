"""Three ways a release gate lies, measured on real agent results.

    python benchmarks/release_gate/study.py            # ~1 min, writes results.json

Data: official pass/fail outcomes of recent coding agents on SWE-bench Verified. Each agent's
500 tasks are treated as the full population, so the true score and true gap are known
exactly, and a gate sees items drawn from it with replacement. A "false pass" is therefore a
fact here, not an estimate. The reuse study is a simulation: it needs a developer who adapts.
"""

import json
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy import stats as sps

from evalpolicy.evalues import _GRID, BettingTest
from evalpolicy.judge import correct, guard_variance
from evalpolicy.reuse import level
from evalpolicy.stats import estimate

HERE = Path(__file__).parent
ALPHA = 0.05
N = 500  # items per gate


def load():
    d = json.loads((HERE / "swebench_verified.json").read_text())["agents"]
    return {n: {k: np.array(list(v), dtype=float) for k, v in a.items()} for n, a in d.items()}


# ------------------------------------------------------------------ 1. looking early


def peeking(seed=1, margin=0.05, every=25, reps=40):
    """Gate "no more than 5 points worse", looking every 25 items and stopping on a verdict."""
    rng, agents = np.random.default_rng(seed), load()
    looks = np.arange(every, N + 1, every)
    crit = sps.t.ppf(1 - ALPHA, looks - 1)
    m = (1 - margin) / 2  # null mean of the paired difference, rescaled from [-1, 1] to [0, 1]
    groups = {"just_too_bad": [], "clearly_bad": [], "fine": []}
    for a, b in permutations(agents, 2):
        gap = (agents[a]["resolved"] - agents[b]["resolved"]).mean()
        if -margin - 0.03 <= gap <= -margin:
            groups["just_too_bad"].append((a, b))
        elif gap < -margin - 0.10:
            groups["clearly_bad"].append((a, b))
        elif gap >= 0.02:
            groups["fine"].append((a, b))
    out = {}
    for name, pairs in groups.items():
        picks = rng.permutation(len(pairs))[:120]
        rows = []
        for a, b in (pairs[i] for i in picks):
            d = agents[a]["resolved"] - agents[b]["resolved"]
            x = d[rng.integers(0, N, size=(reps, N))]
            csum, csq = x.cumsum(1)[:, looks - 1], (x**2).cumsum(1)[:, looks - 1]
            mean = csum / looks
            sd = np.sqrt(np.maximum((csq / looks - mean**2) * looks / (looks - 1), 1e-12))
            t = (mean + margin) / (sd / np.sqrt(looks))
            u = (x + 1) / 2

            def wealth(u, null):
                logs = [np.log1p(c * (u / null - 1)).cumsum(1)[:, looks - 1] for c in _GRID]
                return np.logaddexp.reduce(logs) - math.log(len(_GRID))

            bar = math.log(1 / ALPHA)
            rows.append(
                np.stack(
                    [
                        first(t > crit, t < -crit, looks),
                        first(wealth(u, m) >= bar, wealth(1 - u, 1 - m) >= bar, looks),
                        np.stack([t[:, -1] > crit[-1], np.full(reps, float(N))]),
                    ]
                )
            )
        r = np.concatenate(rows, axis=2)  # method x (passed, items) x run
        out[name] = {"pairs": len(picks), "runs": r.shape[2]}
        for i, meth in enumerate(("fixed_test_peeked", "anytime", "fixed_test_one_look")):
            out[name][meth] = {"pass_rate": r[i, 0].mean(), "median_items": float(np.median(r[i, 1]))}
    return out


def first(up, down, looks):
    """(passed, items used) when stopping at the first look that gives a verdict."""
    stop = up | down
    at = np.where(stop.any(1), stop.argmax(1), len(looks) - 1)
    return np.stack([up[np.arange(len(up)), at], looks[at].astype(float)])


# ------------------------------------------------------------------ 2. trusting a lenient grader


def lenient_grader(seed=2, budget=100, reps=60):
    """Grade with the cheap check, with and without 100 ground-truth labels."""
    rng, agents = np.random.default_rng(seed), load()
    truth = {n: a["resolved"].mean() for n, a in agents.items()}
    cheap = {n: a["no_break"].mean() for n, a in agents.items()}
    names = list(agents)
    flips = [
        (a, b)
        for i, a in enumerate(names)
        for b in names[i + 1 :]
        if (truth[a] - truth[b]) * (cheap[a] - cheap[b]) < 0
    ]
    res = {"below_bar": [], "above_bar": []}
    widths, errors = [], []
    for name in names:
        for case, shift in (("below_bar", 0.0), ("above_bar", -0.10)):
            bar = truth[name] + shift  # exactly at the bar: passing is a coin the gate must not win
            for _ in range(reps):
                ix = rng.integers(0, N, size=N)
                y, f = agents[name]["resolved"][ix], agents[name]["no_break"][ix]
                lab = rng.permutation(N)[:budget]
                labels = [None] * N
                for i in lab:
                    labels[i] = y[i]
                c = correct(f, labels)
                fixed = estimate(
                    c.psi,
                    alpha=ALPHA,
                    method="t",
                    pass_rate=True,
                    extra_variance=guard_variance(budget, N, 1),
                    df=budget - 1,
                )
                only = estimate(y[lab], alpha=ALPHA)
                res[case].append([estimate(f, alpha=ALPHA).lo >= bar, only.lo >= bar, fixed.lo >= bar])
                widths.append([only.hi - only.lo, fixed.hi - fixed.lo])
                errors.append(fixed.mean - truth[name])
    w = np.median(widths, axis=0)
    out = {
        "agents": len(names),
        "labels": budget,
        "mean_overstatement": float(np.mean([cheap[n] - truth[n] for n in names])),
        "pairs": math.comb(len(names), 2),
        "pairs_ranked_backwards": len(flips),
        "corrected_mean_error": float(np.mean(errors)),
        "median_interval_width": {"labels_only": w[0], "corrected": w[1]},
    }
    for case, rows in res.items():
        r = np.mean(rows, axis=0)
        out[case] = {"runs": len(rows), "cheap_grader": r[0], "labels_only": r[1], "corrected": r[2]}
    return out


# ------------------------------------------------------------------ 3. reusing the benchmark


def reuse_chunk(args):
    seed, reps, rounds, margin = args
    rng = np.random.default_rng(seed)
    pop = load()["20250807_openhands_gpt5"]["resolved"]
    bad = pop.mean() - margin  # true quality of every candidate: exactly too bad to ship
    hits = np.zeros(4)
    for _ in range(reps):
        base = pop[rng.integers(0, N, size=N)]

        def propose(cur, touched=0.1, base=base):
            """A tweak changes the outcome on ~10% of tasks. True quality never moves."""
            hit = rng.random(N) < touched
            return np.where(hit, outcomes(rng, base, pop.mean(), bad), cur)

        # A developer who sees scores keeps every tweak that raises the score.
        cur = best = propose(np.zeros(N), 1.0)
        naive = bonf = False
        for _ in range(rounds):
            d = best - base
            se = d.std(ddof=1) / math.sqrt(N)
            p = sps.t.sf((d.mean() + margin) / se, N - 1)
            naive |= p < ALPHA
            bonf |= p < ALPHA / rounds
            new = propose(best)
            best = new if new.mean() > best.mean() else best
        # A developer who sees one bit can only react to that bit.
        passes, sealed = 0, False
        for t in range(1, rounds + 1):
            e = BettingTest(cur - base, bounds=(-1, 1)).log_e_greater(-margin)
            ok = e >= -math.log(level(ALPHA, rounds, t, passes))
            passes += ok
            sealed |= ok
            cur = cur if ok else propose(cur)
        first_look = estimate(propose(np.zeros(N), 1.0) - base, alpha=ALPHA, method="t", allow_wilson=False)
        hits += [first_look.lo >= -margin, naive, bonf, sealed]
    return hits


def outcomes(rng, base, p_base, p_new):
    """New outcomes that agree with the baseline on most tasks and have mean ``p_new``."""
    lose = 0.12
    win = (p_new - p_base * (1 - lose)) / (1 - p_base)
    return (rng.random(N) < np.where(base == 1, 1 - lose, win)).astype(float)


def reuse(pool, reps=2000, rounds=50, margin=0.05):
    k = 8
    hits = sum(pool.map(reuse_chunk, [(100 + i, reps // k, rounds, margin) for i in range(k)])) / reps
    keys = ("one_gate", "scores_visible_no_correction", "scores_visible_bonferroni", "holdout_rule")
    return {"runs": reps, "rounds": rounds, "false_pass": dict(zip(keys, hits.tolist(), strict=True))}


def cost_of_holdout(seed=4, margin=0.05, moved=0.18):
    """What the holdout guarantee costs: items for 80% power, and power at 500 items."""
    rng = np.random.default_rng(seed)

    def power(n, gain, bar, reps=200):
        d = rng.choice(
            [-1.0, 0.0, 1.0], p=[(moved - gain) / 2, 1 - moved, (moved + gain) / 2], size=(reps, n)
        )
        return float(np.mean([BettingTest(x, bounds=(-1, 1)).log_e_greater(-margin) >= bar for x in d]))

    out = {}
    for label, (t, p) in {
        "round_1": (1, 0),
        "round_10_after_5": (10, 5),
        "round_50_after_25": (50, 25),
    }.items():
        lvl = level(ALPHA, 50, t, p)
        bar = -math.log(lvl)
        row = {"level": lvl}
        for who, gain in (("equal_model", 0.0), ("model_5_points_better", 0.05)):
            n = 200
            while power(n, gain, bar) < 0.8:
                n = int(n * 1.15)
            row[who] = {"items_for_80pct_power": round(n, -2), "power_at_500_items": power(500, gain, bar)}
        out[label] = row
    return out


def main():
    with ProcessPoolExecutor(4) as pool:
        a, b, d = pool.submit(peeking), pool.submit(lenient_grader), pool.submit(cost_of_holdout)
        res = {"reuse": reuse(pool), "peeking": a.result(), "lenient_grader": b.result(), "cost": d.result()}
    res = json.loads(json.dumps(res, default=float), parse_float=lambda s: float(f"{float(s):.4g}"))
    (HERE / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
