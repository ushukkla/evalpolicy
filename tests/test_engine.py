import datetime as dt

import numpy as np

from evalpolicy.engine import Verdict, evaluate
from evalpolicy.policy import Policy

from .conftest import bernoulli, make_run

TODAY = dt.date(2026, 12, 10)


def pol(*rules, **settings):
    return Policy.model_validate({"name": "t", "settings": settings, "rules": list(rules)})


def thr(value=0.8, **kw):
    return {"id": "acc", "eval": "e", "type": "threshold", "value": value, **kw}


def reg(margin=0.02, **kw):
    return {"id": "noreg", "eval": "e", "type": "non_regression", "margin": margin, **kw}


def test_clear_pass_and_fail():
    good = evaluate(pol(thr(0.8)), [make_run("e", bernoulli(0.95, 400))], today=TODAY)
    bad = evaluate(pol(thr(0.8)), [make_run("e", bernoulli(0.6, 400))], today=TODAY)
    assert good.verdict == Verdict.PASS and good.exit_code == 0
    assert bad.verdict == Verdict.FAIL and bad.exit_code == 1


def test_inconclusive_reports_items_needed():
    r = evaluate(pol(thr(0.8, min_samples=10)), [make_run("e", bernoulli(0.84, 60, seed=2))], today=TODAY)
    c = r.checks[0]
    assert r.verdict == Verdict.INCONCLUSIVE and r.exit_code == 2
    assert c.n_needed and c.n_needed > 60


def test_on_inconclusive_warn_does_not_block():
    r = evaluate(
        pol(thr(0.8, min_samples=10), on_inconclusive="warn"),
        [make_run("e", bernoulli(0.84, 60, seed=2))],
        today=TODAY,
    )
    assert r.verdict == Verdict.PASS and not r.checks[0].blocking


def test_min_samples_blocks_a_lucky_small_run():
    r = evaluate(pol(thr(0.5, min_samples=50)), [make_run("e", [1] * 20)], today=TODAY)
    assert r.checks[0].verdict == Verdict.INCONCLUSIVE


def test_perfect_score_against_threshold_one():
    assert (
        evaluate(pol(thr(1.0, min_samples=5)), [make_run("e", [1] * 10)], today=TODAY).verdict == Verdict.PASS
    )
    assert (
        evaluate(pol(thr(1.0, min_samples=5)), [make_run("e", [1] * 9 + [0])], today=TODAY).verdict
        == Verdict.FAIL
    )


def test_upper_bound_rule():
    rule = {"id": "tox", "eval": "e", "type": "threshold", "op": "<=", "value": 0.05}
    r = evaluate(pol(rule), [make_run("e", bernoulli(0.01, 800))], today=TODAY)
    assert r.verdict == Verdict.PASS


def test_missing_evidence_fails_closed():
    r = evaluate(pol(thr()), [make_run("other", [1] * 100)], today=TODAY)
    assert r.verdict == Verdict.FAIL
    assert "fails closed" in r.checks[0].reason


def test_epochs_are_collapsed_not_counted():
    r = evaluate(pol(thr(0.5, min_samples=30)), [make_run("e", [1] * 10, epochs=10)], today=TODAY)
    assert r.checks[0].estimate.n == 10
    assert r.checks[0].verdict == Verdict.INCONCLUSIVE


def test_regression_hidden_in_aggregate_is_caught_by_slice():
    """German drops 20 points while English improves: the aggregate looks flat."""
    rng = np.random.default_rng(11)
    n = 600
    langs = ["en"] * n + ["de"] * n
    ids = [f"q{i}" for i in range(2 * n)]
    base = np.concatenate([rng.random(n) < 0.70, rng.random(n) < 0.80]).astype(float)
    cand = base.copy()
    en_zeros = np.flatnonzero(base[:n] == 0.0)
    cand[rng.choice(en_zeros, 130, replace=False)] = 1.0
    de_idx = n + np.flatnonzero(base[n:] == 1.0)
    cand[rng.choice(de_idx, 140, replace=False)] = 0.0
    meta = [{"language": lang} for lang in langs]
    b = make_run("e", base, meta=meta, ids=ids)
    c = make_run("e", cand, meta=meta, ids=ids)

    plain = evaluate(pol(reg(0.05)), [c], [b], today=TODAY)
    sliced = evaluate(pol(reg(0.05, slice_by="language")), [c], [b], today=TODAY)
    assert plain.verdict == Verdict.PASS
    assert sliced.verdict == Verdict.FAIL
    by = {x.slice: x.verdict for x in sliced.checks}
    assert by["language=de"] == Verdict.FAIL and by["language=en"] == Verdict.PASS


def test_paired_test_is_far_more_sensitive_than_comparing_means():
    """Same items, small but real regression; a paired test sees it."""
    rng = np.random.default_rng(4)
    base = (rng.random(1000) < 0.75).astype(float)
    cand = base.copy()
    cand[rng.choice(np.flatnonzero(base == 1), 60, replace=False)] = 0.0
    r = evaluate(pol(reg(0.0)), [make_run("e", cand)], [make_run("e", base)], today=TODAY)
    assert r.verdict == Verdict.FAIL


def test_fingerprint_mismatch_refuses_comparison():
    r = evaluate(
        pol(reg()),
        [make_run("e", [1] * 100, fingerprint="v2")],
        [make_run("e", [1] * 100, fingerprint="v1")],
        today=TODAY,
    )
    assert r.verdict == Verdict.INCONCLUSIVE and "definition changed" in r.checks[0].reason


def test_low_overlap_refuses_comparison():
    c = make_run("e", [1] * 100, ids=[f"a{i}" for i in range(100)])
    b = make_run("e", [1] * 100, ids=[f"a{i}" for i in range(50)] + [f"b{i}" for i in range(50)])
    r = evaluate(pol(reg()), [c], [b], today=TODAY)
    assert r.verdict == Verdict.INCONCLUSIVE and "50%" in r.checks[0].reason


def test_no_baseline_is_not_a_pass():
    r = evaluate(pol(reg()), [make_run("e", [1] * 100)], None, today=TODAY)
    assert r.verdict == Verdict.INCONCLUSIVE


def test_active_and_expired_waivers():
    base = {"name": "t", "rules": [thr(0.9)]}
    bad = [make_run("e", bernoulli(0.5, 300))]
    active = Policy.model_validate(
        {**base, "waivers": [{"rule": "acc", "reason": "r", "approved_by": "lead", "expires": "2026-12-20"}]}
    )
    expired = Policy.model_validate(
        {**base, "waivers": [{"rule": "acc", "reason": "r", "approved_by": "lead", "expires": "2026-12-01"}]}
    )
    ra = evaluate(active, bad, today=TODAY)
    re = evaluate(expired, bad, today=TODAY)
    assert ra.verdict == Verdict.PASS and ra.checks[0].verdict == Verdict.WAIVED
    assert re.verdict == Verdict.FAIL and any("expired" in w for w in re.policy_warnings)


def test_non_waivable_rule_ignores_waiver():
    p = Policy.model_validate(
        {
            "name": "t",
            "rules": [thr(0.9, waivable=False)],
            "waivers": [{"rule": "acc", "reason": "r", "approved_by": "x", "expires": "2026-12-20"}],
        }
    )
    r = evaluate(p, [make_run("e", bernoulli(0.5, 300))], today=TODAY)
    assert r.verdict == Verdict.FAIL


def test_ambiguous_metric_is_an_error():
    runs = [make_run("e", [1] * 50, metric="a"), make_run("e", [1] * 50, metric="b")]
    r = evaluate(pol(thr()), runs, today=TODAY)
    assert r.checks[0].verdict == Verdict.ERROR and r.verdict == Verdict.FAIL


def test_false_pass_rate_is_bounded_by_alpha():
    """A model whose true accuracy sits exactly on the threshold must pass at most
    alpha of the time, even with several rules ANDed (intersection-union test)."""
    rng = np.random.default_rng(0)
    p = pol(thr(0.8, min_samples=10))
    passes = 0
    reps = 1500
    for _ in range(reps):
        x = (rng.random(200) < 0.8).astype(float)
        passes += evaluate(p, [make_run("e", x)], today=TODAY).verdict == Verdict.PASS
    assert passes / reps <= 0.065


def test_holm_controls_false_alarms_across_slices():
    """No real regression anywhere, 10 slices: naive per-slice tests would raise
    a false alarm far more often than alpha; Holm keeps the gate near alpha."""
    rng = np.random.default_rng(1)
    p = pol(reg(0.0, slice_by="s", min_slice_samples=20))
    fails = 0
    reps = 400
    for _ in range(reps):
        n = 1000
        meta = [{"s": f"s{i % 10}"} for i in range(n)]
        base = rng.normal(0.5, 0.2, n)
        cand = base + rng.normal(0, 0.1, n)
        r = evaluate(p, [make_run("e", cand, meta=meta)], [make_run("e", base, meta=meta)], today=TODAY)
        fails += r.verdict == Verdict.FAIL
    assert fails / reps <= 0.07
