import json

import numpy as np
import pytest

from evalpolicy.engine import Verdict, evaluate
from evalpolicy.judge import correct, guard_variance, plan_labels
from evalpolicy.labels import attach_labels, read_labels
from evalpolicy.policy import Policy
from evalpolicy.stats import estimate

from .conftest import make_run


def _items(rng, n, quality, sens, false_pos):
    y = (rng.random(n) < quality).astype(float)
    f = np.where(y == 1, rng.random(n) < sens, rng.random(n) < false_pos).astype(float)
    return f, y


def _label(rng, y, k):
    out = [None] * len(y)
    for i in rng.permutation(len(y))[:k]:
        out[i] = y[i]
    return out


def test_corrected_mean_is_unbiased_for_a_lenient_judge():
    rng = np.random.default_rng(0)
    raw, fixed = [], []
    for _ in range(300):
        f, y = _items(rng, 500, 0.8, 1.0, 0.5)
        c = correct(f, _label(rng, y, 100))
        raw.append(c.judge_mean - 0.8)
        fixed.append(c.psi.mean() - 0.8)
    assert np.mean(raw) > 0.08
    assert abs(np.mean(fixed)) < 0.006


@pytest.mark.parametrize("sens,fpr", [(1.0, 0.5), (0.97, 0.03)])
def test_false_pass_rate_at_the_bar(sens, fpr):
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(800):
        f, y = _items(rng, 1000, 0.9, sens, fpr)
        c = correct(f, _label(rng, y, 100))
        e = estimate(c.psi, method="t", extra_variance=guard_variance(100, 1000, 1), df=99)
        hits += e.lo >= 0.9
    assert hits / 800 <= 0.07


@pytest.mark.parametrize("sens,fpr", [(0.5, 0.5), (1.0, 0.5), (0.98, 0.05)])
def test_false_pass_rate_near_the_ceiling(sens, fpr):
    """A useless judge leaves a plain small sample of labels, where the t interval passes 9%."""
    rng = np.random.default_rng(5)
    wilson = t = 0
    for _ in range(1500):
        f, y = _items(rng, 1000, 0.96, sens, fpr)
        c = correct(f, _label(rng, y, 300))
        kw = dict(method="t", extra_variance=guard_variance(300, 1000, 1), df=299)
        t += estimate(c.psi, **kw).lo >= 0.96
        wilson += estimate(c.psi, pass_rate=True, **kw).lo >= 0.96
    assert wilson / 1500 <= 0.055
    assert wilson <= t
    if sens == fpr:
        assert t / 1500 > 0.07


def test_corrected_pass_rate_interval_agrees_with_its_p_value():
    rng = np.random.default_rng(6)
    for q in (0.05, 0.5, 0.97, 1.0):
        f, y = _items(rng, 400, q, 0.9, 0.3)
        c = correct(f, _label(rng, y, 80))
        e = estimate(
            c.psi, method="t", extra_variance=guard_variance(80, 400, 1), df=79, pass_rate=True, alpha=0.05
        )
        assert 0 <= e.lo < e.hi <= 1
        assert e.p_greater(e.lo) == pytest.approx(0.05, abs=1e-6) or e.lo == 0
        assert e.p_less(e.hi) == pytest.approx(0.05, abs=1e-6) or e.hi == 1
        assert e.p_greater(1.0, inclusive=True) == 1.0  # labels on a sample can't prove "always"


def test_every_item_labelled_is_a_plain_pass_fail_test():
    run = make_run("e", [1.0, 0.0] * 60)
    rows = [{"eval_id": "e", "sample_id": f"q{i}", "label": 1.0} for i in range(120)]
    rep = evaluate(_policy(value=1.0), attach_labels([run], rows))
    assert rep.verdict == Verdict.PASS and rep.checks[0].estimate.n_eff is None


def test_good_judge_narrows_the_interval_and_useless_judge_is_ignored():
    rng = np.random.default_rng(2)
    f, y = _items(rng, 2000, 0.7, 0.98, 0.02)
    lab = _label(rng, y, 200)
    good = correct(f, lab)
    noise = correct((rng.random(2000) < 0.7).astype(float), lab)
    assert good.lam > 0.9 and noise.lam < 0.2
    assert good.psi.std() < 0.6 * noise.psi.std()


def test_perfect_agreement_on_a_small_sample_is_not_certainty():
    assert guard_variance(60, 2000, 1.0) > 0
    assert guard_variance(500, 500, 1.0) == 0


def test_all_items_labelled_returns_the_human_scores():
    y = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    np.testing.assert_allclose(correct([1.0] * 6, y).psi, y)


def test_active_plan_is_reproducible_unbiased_and_saves_labels():
    rng = np.random.default_rng(3)
    ids = [f"q{i}" for i in range(1000)]
    unsure = rng.random(1000) < 0.2
    active, uniform = [], []
    for rep in range(300):
        y = (rng.random(1000) < 0.8).astype(float)
        wrong = unsure & (rng.random(1000) < 0.4)  # the judge errs only where it is unsure
        f = np.where(wrong, 1 - y, y)
        for unc, out in ((np.where(unsure, 1.0, 0.02), active), (None, uniform)):
            plan = dict(plan_labels(ids, 100, uncertainty=unc, seed=str(rep)))
            c = correct(
                f, [y[i] if q in plan else None for i, q in enumerate(ids)], [plan.get(q, 1.0) for q in ids]
            )
            out.append(c.psi.mean() - y.mean())
    assert abs(np.mean(active)) < 0.005
    assert np.std(active) < 0.85 * np.std(uniform)
    assert plan_labels(ids, 50, seed="a") == plan_labels(ids, 50, seed="a") != plan_labels(ids, 50, seed="b")


# ------------------------------------------------------------------ through the engine


def _policy(**rule):
    base = {"id": "r", "eval": "e", "type": "threshold", "value": 0.8, "judge": {"min_labels": 100}}
    return Policy.model_validate({"name": "p", "rules": [base | rule]})


def _judged_run(seed, quality, sens=1.0, fpr=0.6, k=150, n=1000, model="m", meta=None):
    rng = np.random.default_rng(seed)
    f, y = _items(rng, n, quality, sens, fpr)
    run = make_run("e", f, model=model, meta=meta)
    rows = [
        {"eval_id": "e", "sample_id": f"q{i}", "label": v}
        for i, v in enumerate(_label(rng, y, k))
        if v is not None
    ]
    return run, attach_labels([run], rows)


def test_gate_blocks_what_a_lenient_judge_would_ship():
    raw, labelled = _judged_run(0, 0.65)
    naive = Policy.model_validate(
        {"name": "p", "rules": [{"id": "r", "eval": "e", "type": "threshold", "value": 0.8}]}
    )
    assert evaluate(naive, [raw]).verdict == Verdict.PASS
    rep = evaluate(_policy(), labelled)
    assert rep.verdict == Verdict.FAIL
    assert "estimated bias +0." in rep.checks[0].notes[0]


def test_gate_passes_a_good_model_and_needs_labels():
    raw, labelled = _judged_run(1, 0.93)
    assert evaluate(_policy(), labelled).verdict == Verdict.PASS
    rep = evaluate(_policy(), [raw])
    assert rep.verdict == Verdict.INCONCLUSIVE and "0 human labels" in rep.checks[0].reason


def test_regression_corrects_both_sides():
    _, base = _judged_run(2, 0.85, fpr=0.1, sens=0.98, model="old")
    _, cand = _judged_run(3, 0.60, fpr=0.9, model="new")  # worse, but the judge likes its style
    rule = {"type": "non_regression", "margin": 0.05}
    p = Policy.model_validate({"name": "p", "rules": [{"id": "r", "eval": "e", "judge": {}} | rule]})
    rep = evaluate(p, cand, base)
    assert cand[0].samples and rep.checks[0].estimate.mean < -0.1
    assert rep.verdict == Verdict.FAIL
    assert len(rep.checks[0].notes) == 2


def test_slice_without_enough_labels_blocks():
    meta = [{"lang": "de" if i < 100 else "en"} for i in range(1000)]
    _, labelled = _judged_run(4, 0.95, meta=meta)
    rep = evaluate(_policy(slice_by="lang"), labelled)
    de = next(c for c in rep.checks if c.slice == "lang=de")
    assert de.verdict == Verdict.INCONCLUSIVE and "human labels" in de.reason
    assert rep.verdict == Verdict.INCONCLUSIVE


def test_epochs_are_refused_with_a_judge():
    run = make_run("e", [1.0] * 200, epochs=2)
    rep = evaluate(_policy(), [run])
    assert rep.checks[0].verdict == Verdict.ERROR and "epoch" in rep.checks[0].reason


def test_label_files_reject_anything_that_biases_the_sample(tmp_path):
    run = make_run("e", [1.0] * 10)
    row = {"eval_id": "e", "sample_id": "q1", "label": 1}
    for rows, msg in (
        ([row, {**row, "sample_id": "q2", "label": None}], "no label yet"),
        ([row, row], "twice"),
        ([row, {**row, "sample_id": "nope"}], "match no result"),
        ([{**row, "label_prob": 0.1}, {**row, "sample_id": "q2"}], "not all"),
    ):
        f = tmp_path / "l.jsonl"
        f.write_text("\n".join(json.dumps(r) for r in rows))
        with pytest.raises(ValueError, match=msg):
            attach_labels([run], read_labels(f))
