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
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .policy import NonRegressionRule, Policy, ThresholdRule, Waiver, validate_waivers
from .schema import EvalRun, RunSet
from .stats import Estimate, estimate, holm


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

    @property
    def exit_code(self) -> int:
        return {Verdict.PASS: 0, Verdict.FAIL: 1, Verdict.INCONCLUSIVE: 2}[self.verdict]

    def to_dict(self) -> dict[str, Any]:
        def est(e: Estimate | None):
            if e is None:
                return None
            return {
                "mean": e.mean,
                "lo": e.lo,
                "hi": e.hi,
                "level": e.level,
                "se": e.se,
                "n": e.n,
                "n_clusters": e.n_clusters,
                "method": e.method,
            }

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
            "checks": [
                {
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
                    "estimate": est(c.estimate),
                    "p_pass": c.p_pass,
                    "p_fail": c.p_fail,
                    "p_fail_holm": c.p_fail_adj,
                    "n_needed": c.n_needed,
                    "owner": c.owner,
                    "candidate_mean": c.candidate_mean,
                    "baseline_mean": c.baseline_mean,
                    "waiver": c.waiver.model_dump(mode="json") if c.waiver else None,
                    "notes": c.notes,
                }
                for c in self.checks
            ],
        }


def evaluate(
    policy: Policy,
    candidate: list[EvalRun],
    baseline: list[EvalRun] | None = None,
    *,
    today: dt.date | None = None,
) -> Report:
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

    # Holm across every fail claim in this gate run.
    idx = [i for i, c in enumerate(checks) if c.p_fail is not None]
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
            c.verdict == Verdict.INCONCLUSIVE and policy.settings.on_inconclusive == "block"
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
        if c.estimate is not None and c.null is not None:
            c.n_needed = c.estimate.n_needed(c.null, alpha)
            if c.n_needed is not None:
                c.n_needed = max(c.n_needed, c._min_samples, c.estimate.n + 1)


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
            _threshold(c, rule, items, alpha)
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
        _regression(c, rule, items, alpha)
        if slice_ is None and overlap < 1.0:
            c.notes.append(f"paired on {len(paired)}/{len(citems)} candidate items ({overlap:.0%})")
        out.append(c)
    return out


def _threshold(c: Check, rule: ThresholdRule, items, alpha: float) -> None:
    vals = [v for _, v, _ in items]
    est = estimate(vals, _clusters(items, rule.cluster_by), alpha=alpha, method=rule.method)
    c.estimate, c.null = est, rule.value
    c.candidate_mean = est.mean
    c.requirement = f"{c.metric} {rule.op} {rule.value}"
    if rule.op == ">=":
        c.p_pass, c.p_fail = est.p_greater(rule.value, inclusive=True), est.p_less(rule.value)
    else:
        c.p_pass, c.p_fail = est.p_less(rule.value, inclusive=True), est.p_greater(rule.value)


def _regression(c: Check, rule: NonRegressionRule, items, alpha: float) -> None:
    sign = 1.0 if rule.higher_is_better else -1.0
    deltas = [sign * (cv - bv) for _, cv, _, bv in items]
    clusters = None
    if rule.cluster_by:
        clusters = [str(m.get(rule.cluster_by, f"__item__{sid}")) for sid, _, m, _ in items]
    method = "t" if rule.method in ("auto", "wilson") else rule.method
    est = estimate(deltas, clusters, alpha=alpha, method=method, allow_wilson=False)
    c.estimate, c.null = est, -rule.margin
    c.candidate_mean = sum(cv for _, cv, _, _ in items) / len(items)
    c.baseline_mean = sum(bv for _, _, _, bv in items) / len(items)
    better = "higher" if rule.higher_is_better else "lower"
    c.requirement = f"Δ{c.metric} ≥ −{rule.margin} vs baseline ({better} is better)"
    c.p_pass, c.p_fail = est.p_greater(-rule.margin, inclusive=True), est.p_less(-rule.margin)
