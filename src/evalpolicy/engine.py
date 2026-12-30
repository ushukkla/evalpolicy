"""Evaluate a policy against candidate (and baseline) runs.

Decision procedure
------------------
Each check has two one-sided tests:

* **pass test**: H1 = "the requirement holds" (metric above threshold, or candidate
  no worse than baseline minus margin).
* **fail test**: H1 = "the requirement is violated".

A gate is an AND over checks, i.e. an *intersection-union test*: the gate claims
"everything passes" only if every pass test rejects at level alpha, and that
already bounds the chance of wrongly passing a bad model at alpha. No multiplicity
correction is needed on the pass side; Bonferroni here would just make the gate
needlessly hard to pass.

Fail claims are the opposite: with many rules and slices, *some* check will look
bad by chance. Fail p-values are Holm-adjusted across the whole gate, so the
family-wise chance of a false alarm stays at alpha.

Anything that is neither a confident pass nor a confident fail is INCONCLUSIVE,
with an estimate of how many items would resolve it. Missing evidence fails closed.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from scipy import stats as sps

from .judge import Corrected, correct, guard_variance
from .policy import NonRegressionRule, Policy, PolicyError, ThresholdRule, Waiver, validate_waivers
from .reuse import HoldoutLedger, wear
from .schema import EvalRun, RunSet
from .stats import Estimate, estimate, holm

NORMAL_80 = 0.8416  # z-value for 80% power


class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"
    WAIVED = "waived"
    SKIPPED = "skipped"
    ERROR = "error"


@dataclass
class Check:
    rule_id: str
    eval_id: str
    metric: str | None
    kind: str
    slice: str | None = None
    verdict: Verdict | None = None  # None until decided
    reason: str = ""
    blocking: bool = True
    estimate: Estimate | None = None
    null: float | None = None
    requirement: str = ""
    p_pass: float | None = None
    p_fail: float | None = None
    p_fail_adj: float | None = None
    n_needed: int | None = None
    owner: str | None = None
    waiver: Waiver | None = None
    candidate_mean: float | None = None
    baseline_mean: float | None = None
    notes: list[str] = field(default_factory=list)
    sealed: bool = False  # holdout check: numbers may only go to the audit file
    _min_samples: int = 1

    @property
    def name(self) -> str:
        return f"{self.rule_id}[{self.slice}]" if self.slice else self.rule_id


@dataclass
class Report:
    policy: str
    lineage: list[str]
    alpha: float
    on_inconclusive: str
    checks: list[Check]
    verdict: Verdict
    candidate_models: list[str]
    baseline_models: list[str]
    policy_warnings: list[str]
    generated_at: str
    interim: bool = False

    @property
    def exit_code(self) -> int:
        return {Verdict.PASS: 0, Verdict.FAIL: 1, Verdict.INCONCLUSIVE: 2}[self.verdict]

    def to_dict(self, *, unseal: bool = False) -> dict[str, Any]:
        """JSON-ready report. Holdout numbers are withheld unless ``unseal`` is set; an
        unsealed report must not reach anyone who shapes the next candidate."""
        return {
            "policy": self.policy,
            "lineage": self.lineage,
            "verdict": self.verdict.value,
            "exit_code": self.exit_code,
            "alpha": self.alpha,
            "on_inconclusive": self.on_inconclusive,
            "candidate_models": self.candidate_models,
            "baseline_models": self.baseline_models,
            "policy_warnings": self.policy_warnings,
            "generated_at": self.generated_at,
            "interim": self.interim,
            "checks": [_check_dict(c, unseal) for c in self.checks],
        }


def _check_dict(c: Check, unseal: bool) -> dict[str, Any]:
    e = c.estimate
    out = {
        "name": c.name,
        "rule": c.rule_id,
        "eval": c.eval_id,
        "metric": c.metric,
        "kind": c.kind,
        "slice": c.slice,
        "verdict": c.verdict.value,
        "blocking": c.blocking,
        "reason": c.reason,
        "requirement": c.requirement,
        "estimate": None
        if e is None
        else {
            "mean": e.mean,
            "lo": e.lo,
            "hi": e.hi,
            "level": e.level,
            "se": e.se,
            "n": e.n,
            "n_clusters": e.n_clusters,
            "method": e.method,
        },
        "p_pass": c.p_pass,
        "p_fail": c.p_fail,
        "p_fail_holm": c.p_fail_adj,
        "n_needed": c.n_needed,
        "owner": c.owner,
        "candidate_mean": c.candidate_mean,
        "baseline_mean": c.baseline_mean,
        "waiver": c.waiver.model_dump(mode="json") if c.waiver else None,
        "notes": c.notes,
        "sealed": c.sealed,
    }
    if c.sealed and not unseal:
        for key in ("estimate", "p_pass", "p_fail", "p_fail_holm", "n_needed", "candidate_mean"):
            out[key] = None
        out["baseline_mean"] = None
    return out


def evaluate(
    policy: Policy,
    candidate: list[EvalRun],
    baseline: list[EvalRun] | None = None,
    *,
    today: dt.date | None = None,
    ledger: HoldoutLedger | None = None,
    interim: bool = False,
) -> Report:
    """Evaluate ``policy``.

    ``ledger`` is required by ``holdout`` rules. ``interim=True`` declares that the results
    are partial and more may follow: every rule must then use the ``anytime`` method, since
    any other test loses its error guarantee once somebody looks early.
    """
    if interim:
        unsafe = [r.id for r in policy.rules if not r.anytime]
        if unsafe:
            raise PolicyError(
                f"rules {unsafe} are only valid on complete results; set `method: anytime` on them "
                "to allow interim looks"
            )
    today = today or dt.date.today()
    alpha = policy.settings.alpha
    cand = RunSet(candidate)
    base = RunSet(baseline or [])

    warnings = validate_waivers(policy, today)
    active: dict[str, Waiver] = {}
    for w in policy.waivers:
        if any(f"'{w.rule}'" in p for p in warnings):
            continue
        if w.expires < today:
            warnings.append(f"waiver for '{w.rule}' expired on {w.expires} and is ignored")
            continue
        active[w.rule] = w

    checks: list[Check] = []
    for rule in policy.rules:
        checks.extend(_checks_for_rule(rule, policy, cand, base, baseline is not None, alpha))

    _decide_holdouts(checks, policy, cand, base, ledger)

    # Holm across every fail claim in this gate run.
    idx = [i for i, c in enumerate(checks) if c.p_fail is not None and not c.sealed]
    for i, adj in zip(idx, holm([checks[i].p_fail for i in idx]), strict=True):
        checks[i].p_fail_adj = adj

    for c in checks:
        _decide(c, alpha)
        if c.verdict in (Verdict.FAIL, Verdict.INCONCLUSIVE) and c.rule_id in active:
            c.waiver = active[c.rule_id]
            c.notes.append(
                f"was {c.verdict.value}; waived by {c.waiver.approved_by} until {c.waiver.expires}"
            )
            c.verdict = Verdict.WAIVED
        c.blocking = c.verdict in (Verdict.FAIL, Verdict.ERROR) or (
            c.verdict == Verdict.INCONCLUSIVE and (policy.settings.on_inconclusive == "block" or c.sealed)
        )

    if any(c.blocking and c.verdict in (Verdict.FAIL, Verdict.ERROR) for c in checks):
        overall = Verdict.FAIL
    elif any(c.blocking for c in checks):
        overall = Verdict.INCONCLUSIVE
    else:
        overall = Verdict.PASS

    return Report(
        policy=policy.name,
        lineage=policy.lineage,
        alpha=alpha,
        on_inconclusive=policy.settings.on_inconclusive,
        checks=checks,
        verdict=overall,
        candidate_models=sorted({r.model for r in candidate}),
        baseline_models=sorted({r.model for r in (baseline or [])}),
        policy_warnings=warnings,
        generated_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        interim=interim,
    )


# --------------------------------------------------------------------------- internals


def _decide(c: Check, alpha: float) -> None:
    if c.verdict is not None:
        return  # fixed during construction (missing data, config error, skipped slice...)
    if c.p_pass is None:
        c.verdict, c.reason = Verdict.ERROR, "internal: check was never computed"
        return
    enough = c.estimate is not None and c.estimate.n >= c._min_samples
    if c.p_pass < alpha and enough:
        c.verdict, c.reason = Verdict.PASS, "requirement holds at the stated confidence"
    elif c.p_fail_adj is not None and c.p_fail_adj < alpha:
        c.verdict, c.reason = Verdict.FAIL, "requirement violated at the stated confidence (Holm-adjusted)"
    else:
        c.verdict = Verdict.INCONCLUSIVE
        if not enough:
            c.reason = (
                f"only {c.estimate.n if c.estimate else 0} items; rule needs min_samples={c._min_samples}"
            )
        else:
            c.reason = "interval straddles the requirement"
        if c.estimate is not None and c.estimate.df is not None and enough:
            more = _labels_factor(c.estimate, c.null)
            c.notes.append(
                f"human labels are the bottleneck: about {more:.1f}x as many would settle this"
                if more
                else "the corrected score sits on the requirement; more labels are unlikely to settle it"
            )
        elif c.estimate is not None and c.null is not None:
            c.n_needed = c.estimate.n_needed(c.null, alpha)
            if c.n_needed is not None:
                c.n_needed = max(c.n_needed, c._min_samples, c.estimate.n + 1)


def _labels_factor(e: Estimate, null: float) -> float | None:
    """How many times more labels would resolve a judge-corrected check, if the estimate holds."""
    gap = abs(e.mean - null)
    if gap < 1e-9:
        return None
    z = float(sps.t.ppf((1 + e.level) / 2, e.df))  # level is 1 - 2*alpha
    # A pass rate is tested with the spread it would have at the bar (Wilson).
    se0 = (null * (1 - null) / e.n_eff) ** 0.5 if e.n_eff and 0 < null < 1 else e.se
    factor = ((z * se0 + NORMAL_80 * e.se) / gap) ** 2
    return factor if factor <= 100 else None


def _decide_holdouts(
    checks: list[Check], policy: Policy, cand: RunSet, base: RunSet, ledger: HoldoutLedger | None
) -> None:
    """Decide holdout checks: one shared yes/no per held-out eval, charged to the ledger."""
    held = {r.id: r for r in policy.rules if r.holdout}
    groups: dict[str, list[Check]] = defaultdict(list)
    for c in checks:
        if c.rule_id in held:
            c.sealed = True
            groups[c.eval_id].append(c)

    for eval_id, group in groups.items():
        # Verdicts fixed so far depend on which items exist, never on their scores.
        broken = [c for c in group if c.verdict not in (None, Verdict.SKIPPED)]
        live = [c for c in group if c.verdict is None]
        if not live:
            continue

        def close(verdict: Verdict, reason: str, live=live) -> None:
            for c in live:
                c.verdict, c.reason = verdict, reason

        if broken:
            close(Verdict.INCONCLUSIVE, f"not evaluated: '{broken[0].name}' could not be computed")
            continue
        if ledger is None:
            close(Verdict.ERROR, "holdout rules need a ledger (`--ledger FILE`) to count reuse")
            continue

        rules = [held[c.rule_id] for c in live]
        rounds = min(r.holdout.rounds for r in rules)
        runs = [cand.get(eval_id, c.metric) for c in live] + [base.get(eval_id, c.metric) for c in live]
        ids = sorted({s.sample_id for r in runs[: len(live)] for s in r.samples})
        bench = ledger.open(eval_id, ids, rounds=rounds, alpha=policy.settings.alpha)
        digest = _comparison_digest(rules, runs)
        replay = digest in bench.seen
        if replay:  # a re-run of the same comparison reveals nothing new, so it is free
            ok = bench.seen[digest]
        elif bench.exhausted:
            close(
                Verdict.INCONCLUSIVE,
                f"all {bench.rounds} planned rounds on these items are used; write new held-out items",
            )
            continue
        else:
            lvl = bench.next_level()
            ok = all(c.p_pass <= lvl and c.estimate.n >= c._min_samples for c in live)
            model = next(r.model for r in runs if r is not None)
            ledger.record(bench, digest, ok, model)
        note = f"holdout round {bench.used} of {bench.rounds}" + (" (unchanged re-run)" if replay else "")
        if not bench.exhausted:
            note += (
                f"; next round needs ~{wear(bench.alpha, bench.next_level()):.1f}x the items of a first gate"
            )
        close(
            Verdict.PASS if ok else Verdict.INCONCLUSIVE,
            "certified on held-out items" if ok else "not certified on held-out items (numbers are sealed)",
        )
        for c in live:
            c.notes.append(note)


def _comparison_digest(rules: list, runs: list[EvalRun | None]) -> str:
    h = hashlib.sha256()
    for r in rules:
        h.update(r.model_dump_json().encode())
    for run in runs:
        rows = sorted((s.sample_id, s.epoch, s.score) for s in run.samples) if run else None
        h.update(json.dumps(rows).encode())
    return h.hexdigest()[:32]


def _clusters(items: list[tuple[str, float, dict]], key: str | None):
    if key is None:
        return None
    return [str(meta.get(key, f"__item__{sid}")) for sid, _, meta in items]


def _slices(items, key: str):
    groups: dict[str, list] = defaultdict(list)
    for it in items:
        groups[str(it[2].get(key, "<missing>"))].append(it)
    return dict(sorted(groups.items()))


def _checks_for_rule(rule, policy: Policy, cand: RunSet, base: RunSet, have_baseline: bool, alpha: float):
    owner = policy.owner_of(rule.eval)
    kind = rule.type

    def new(slice_: str | None = None) -> Check:
        return Check(
            rule_id=rule.id,
            eval_id=rule.eval,
            metric=rule.metric,
            kind=kind,
            slice=slice_,
            owner=owner,
            _min_samples=rule.min_slice_samples if slice_ else rule.min_samples,
        )

    try:
        crun = cand.get(rule.eval, rule.metric)
    except ValueError as e:
        c = new()
        c.verdict, c.reason = Verdict.ERROR, str(e)
        return [c]
    if crun is None:
        c = new()
        c.verdict = Verdict.FAIL
        c.reason = (
            f"no candidate results for eval '{rule.eval}'"
            + (f" metric '{rule.metric}'" if rule.metric else "")
            + " (missing evidence fails closed)"
        )
        return [c]

    citems = [(sid, v, m) for sid, (v, m) in crun.collapse_epochs().items()]
    cjudge = None
    if rule.judge:
        cjudge, problem = _judge_correction(rule, crun, "candidate")
        if problem:
            c = new()
            c.metric = crun.metric
            c.verdict, c.reason = problem
            return [c]

    if isinstance(rule, ThresholdRule):
        units = [(None, citems)]
        if rule.slice_by:
            units += [(f"{rule.slice_by}={k}", g) for k, g in _slices(citems, rule.slice_by).items()]
        out = []
        for slice_, items in units:
            c = new(slice_)
            c.metric = crun.metric
            if slice_ and len(items) < rule.min_slice_samples:
                c.verdict, c.blocking = Verdict.SKIPPED, False
                c.reason = f"{len(items)} items < min_slice_samples={rule.min_slice_samples}"
                out.append(c)
                continue
            _threshold(c, rule, items, alpha, cjudge)
            out.append(c)
        return out

    assert isinstance(rule, NonRegressionRule)
    if not have_baseline:
        c = new()
        c.metric = crun.metric
        c.verdict = Verdict.INCONCLUSIVE
        c.p_pass = c.p_fail = None
        c.reason = "no baseline supplied; regression cannot be assessed"
        return [c]
    try:
        brun = base.get(rule.eval, crun.metric)
    except ValueError as e:
        c = new()
        c.verdict, c.reason = Verdict.ERROR, str(e)
        return [c]
    if brun is None:
        c = new()
        c.metric = crun.metric
        c.verdict = Verdict.INCONCLUSIVE
        c.reason = f"baseline has no results for '{rule.eval}/{crun.metric}'"
        return [c]
    if crun.fingerprint and brun.fingerprint and crun.fingerprint != brun.fingerprint:
        c = new()
        c.metric = crun.metric
        c.verdict = Verdict.INCONCLUSIVE
        c.reason = (
            "eval definition changed between baseline and candidate "
            f"({brun.fingerprint} -> {crun.fingerprint}); re-run the baseline"
        )
        return [c]

    bjudge = None
    if rule.judge:
        bjudge, problem = _judge_correction(rule, brun, "baseline")
        if problem:
            c = new()
            c.metric = crun.metric
            c.verdict, c.reason = problem
            return [c]

    bmap = brun.collapse_epochs()
    paired = [(sid, v, m, bmap[sid][0]) for sid, v, m in citems if sid in bmap]
    overlap = len(paired) / len(citems) if citems else 0.0

    units = [(None, paired)]
    if rule.slice_by:
        groups: dict[str, list] = defaultdict(list)
        for p in paired:
            groups[str(p[2].get(rule.slice_by, "<missing>"))].append(p)
        units += [(f"{rule.slice_by}={k}", g) for k, g in sorted(groups.items())]

    out = []
    for slice_, items in units:
        c = new(slice_)
        c.metric = crun.metric
        if slice_ is None and overlap < rule.min_overlap:
            c.verdict = Verdict.INCONCLUSIVE
            c.reason = (
                f"only {overlap:.0%} of candidate items appear in the baseline "
                f"(min_overlap={rule.min_overlap:.0%}); paired comparison refused"
            )
            out.append(c)
            continue
        if slice_ and len(items) < rule.min_slice_samples:
            c.verdict, c.blocking = Verdict.SKIPPED, False
            c.reason = f"{len(items)} paired items < min_slice_samples={rule.min_slice_samples}"
            out.append(c)
            continue
        if not items:
            c.verdict, c.reason = Verdict.INCONCLUSIVE, "no paired items"
            out.append(c)
            continue
        _regression(c, rule, items, alpha, cjudge, bjudge)
        if slice_ is None and overlap < 1.0:
            c.notes.append(f"paired on {len(paired)}/{len(citems)} candidate items ({overlap:.0%})")
        out.append(c)
    return out


@dataclass
class _Judged:
    """Judge-corrected scores by item id."""

    psi: dict[str, float]
    labelled: set[str]
    fit: Corrected


def _judge_correction(rule, run: EvalRun, side: str):
    """Returns ``(_Judged, None)`` or ``(None, (verdict, reason))``."""
    try:
        labels = run.human_labels()
        if len(labels) < rule.judge.min_labels:
            return None, (
                Verdict.INCONCLUSIVE,
                f"{side} has {len(labels)} human labels, rule needs {rule.judge.min_labels}: an uncorrected "
                "judge score is not evidence. Pick items with `evalpolicy label plan`",
            )
        ids = [s.sample_id for s in run.samples]
        y = [labels.get(i, (None, None))[0] for i in ids]
        # A plan with unequal probabilities must say so for the items it picked; the
        # probability of items that were not picked never enters the estimate.
        weighted = [p for _, p in labels.values() if p is not None]
        probs = [labels.get(i, (None, 1.0))[1] for i in ids] if weighted else None
        fit = correct([s.score for s in run.samples], y, probs)
    except ValueError as e:
        return None, (Verdict.ERROR, f"{side}: {e}")
    return _Judged(dict(zip(ids, fit.psi.tolist(), strict=True)), set(labels), fit), None


def _judged_estimate(c: Check, rule, ids, values, clusters, sides: list[_Judged], alpha: float):
    """Interval on corrected scores. Precision is set by the labels, not the item count."""
    need = rule.judge.min_slice_labels if c.slice else rule.judge.min_labels
    counts = [sum(i in j.labelled for i in ids) for j in sides]
    if min(counts) < need:
        c.verdict = Verdict.INCONCLUSIVE
        c.reason = f"only {min(counts)} human labels among these items; rule needs {need}"
        return None
    extra = sum(guard_variance(n, len(ids), j.fit.span) for n, j in zip(counts, sides, strict=True))
    groups = []
    for j in sides:
        lab = [k for k, i in enumerate(ids) if i in j.labelled]
        groups.append(len({clusters[k] for k in lab}) if clusters else len(lab))
    if min(groups) < 2:
        c.verdict, c.reason = Verdict.INCONCLUSIVE, "human labels cover a single cluster"
        return None
    if c.slice is None:
        for name, j in zip(("candidate", "baseline"), sides, strict=False):
            agree = f", agrees with humans on {j.fit.agreement:.0%}" if j.fit.agreement is not None else ""
            c.notes.append(
                f"{name} judge corrected with {len(j.labelled)} human labels: raw judge mean "
                f"{j.fit.judge_mean:.3f}, estimated bias {j.fit.bias:+.3f}{agree}"
            )
    # One side with 0/1 scores is a pass rate. A difference of two is not, and keeps the t interval.
    pass_rate = len(sides) == 1 and sides[0].fit.agreement is not None
    if pass_rate and counts[0] == len(ids):  # nothing left to correct: these are the labels
        return estimate([round(v, 9) for v in values], clusters, alpha=alpha)
    return estimate(
        values,
        clusters,
        alpha=alpha,
        method="t",
        extra_variance=extra,
        df=min(groups) - 1,
        pass_rate=pass_rate,
    )


def _threshold(c: Check, rule: ThresholdRule, items, alpha: float, judged: _Judged | None = None) -> None:
    c.null = rule.value
    c.requirement = f"{c.metric} {rule.op} {rule.value}"
    clusters = _clusters(items, rule.cluster_by)
    if judged:
        ids = [sid for sid, _, _ in items]
        est = _judged_estimate(c, rule, ids, [judged.psi[i] for i in ids], clusters, [judged], alpha)
        if est is None:
            return
    else:
        method = "anytime" if rule.holdout else rule.method
        try:
            est = estimate([v for _, v, _ in items], clusters, alpha=alpha, method=method, bounds=rule.bounds)
        except ValueError as e:
            c.verdict, c.reason = Verdict.ERROR, str(e)
            return
    c.estimate = est
    c.candidate_mean = est.mean
    if rule.op == ">=":
        c.p_pass, c.p_fail = est.p_greater(rule.value, inclusive=True), est.p_less(rule.value)
    else:
        c.p_pass, c.p_fail = est.p_less(rule.value, inclusive=True), est.p_greater(rule.value)


def _regression(
    c: Check,
    rule: NonRegressionRule,
    items,
    alpha: float,
    cjudge: _Judged | None = None,
    bjudge: _Judged | None = None,
) -> None:
    sign = 1.0 if rule.higher_is_better else -1.0
    better = "higher" if rule.higher_is_better else "lower"
    c.requirement = f"Δ{c.metric} ≥ −{rule.margin} vs baseline ({better} is better)"
    c.null = -rule.margin
    ids = [sid for sid, _, _, _ in items]
    cvals, bvals = [cv for _, cv, _, _ in items], [bv for _, _, _, bv in items]
    if cjudge and bjudge:
        cvals, bvals = [cjudge.psi[i] for i in ids], [bjudge.psi[i] for i in ids]
    deltas = [sign * (cv - bv) for cv, bv in zip(cvals, bvals, strict=True)]
    clusters = None
    if rule.cluster_by:
        clusters = [str(m.get(rule.cluster_by, f"__item__{sid}")) for sid, _, m, _ in items]
    if cjudge and bjudge:
        est = _judged_estimate(c, rule, ids, deltas, clusters, [cjudge, bjudge], alpha)
        if est is None:
            return
    else:
        method = "anytime" if rule.holdout else "t" if rule.method in ("auto", "wilson") else rule.method
        lo, hi = rule.bounds
        try:
            if method == "anytime" and not all(lo <= v <= hi for v in (*cvals, *bvals)):
                raise ValueError(f"scores fall outside the declared bounds [{lo:g}, {hi:g}]; set `bounds:`")
            est = estimate(
                deltas, clusters, alpha=alpha, method=method, allow_wilson=False, bounds=(lo - hi, hi - lo)
            )
        except ValueError as e:
            c.verdict, c.reason = Verdict.ERROR, str(e)
            return
    c.estimate = est
    c.candidate_mean = sum(cvals) / len(cvals)
    c.baseline_mean = sum(bvals) / len(bvals)
    c.p_pass, c.p_fail = est.p_greater(-rule.margin, inclusive=True), est.p_less(-rule.margin)
