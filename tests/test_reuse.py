import json
import math

import numpy as np
import pytest
from click.testing import CliRunner

from evalpolicy.adapters.jsonl import write_jsonl
from evalpolicy.cli import main
from evalpolicy.engine import Verdict, evaluate
from evalpolicy.policy import Policy, PolicyError, load_policy
from evalpolicy.report import to_markdown, to_text
from evalpolicy.reuse import HoldoutLedger, LedgerError, level

from .conftest import bernoulli, make_run


def _policy(rounds=20, **rule):
    r = {"id": "secret", "eval": "h", "type": "threshold", "value": 0.8, "holdout": {"rounds": rounds}} | rule
    return Policy.model_validate({"name": "p", "rules": [r]})


@pytest.mark.parametrize("rounds", [1, 7, 60])
def test_levels_sum_to_at_most_alpha_over_every_history(rounds):
    total = sum(
        math.comb(t - 1, p) * level(0.05, rounds, t, p) for t in range(1, rounds + 1) for p in range(t)
    )
    assert total <= 0.05 + 1e-12


def test_each_round_is_charged_and_reruns_are_free(tmp_path):
    led = HoldoutLedger(tmp_path / "l.jsonl")
    good, other = make_run("h", bernoulli(0.97, 1500, 1)), make_run("h", bernoulli(0.97, 1500, 2))
    assert evaluate(_policy(), [good], ledger=led).verdict == Verdict.PASS
    assert evaluate(_policy(), [good], ledger=led).verdict == Verdict.PASS
    assert led.benchmarks[0].used == 1
    evaluate(_policy(), [other], ledger=led)
    assert led.benchmarks[0].used == 2
    again = HoldoutLedger(tmp_path / "l.jsonl")  # survives a reload
    assert (again.benchmarks[0].used, again.benchmarks[0].passes) == (2, 2)


def test_only_one_bit_leaves_the_gate(tmp_path):
    led = HoldoutLedger(tmp_path / "l.jsonl")
    meta = [{"lang": "de" if i % 2 else "en"} for i in range(1500)]
    scores = [0.0 if (i % 2 and i % 3) else 1.0 for i in range(1500)]  # only German is bad
    rep = evaluate(_policy(slice_by="lang"), [make_run("h", scores, meta=meta)], ledger=led)
    assert {c.verdict for c in rep.checks} == {Verdict.INCONCLUSIVE}  # does not say which slice
    public = rep.to_dict()["checks"]
    assert all(c["estimate"] is None and c["p_pass"] is None and c["candidate_mean"] is None for c in public)
    mean = f"{np.mean(scores):.3f}"
    assert mean not in to_text(rep) and mean not in to_markdown(rep) and "sealed" in to_text(rep)
    audit = rep.to_dict(unseal=True)["checks"]
    assert audit[0]["estimate"]["mean"] == pytest.approx(np.mean(scores))


def test_holdout_blocks_even_when_policy_only_warns(tmp_path):
    p = _policy().model_copy(deep=True)
    p.settings.on_inconclusive = "warn"
    rep = evaluate(p, [make_run("h", bernoulli(0.5, 500))], ledger=HoldoutLedger(tmp_path / "l"))
    assert rep.exit_code == 2


def test_exhausted_benchmark_and_fresh_items(tmp_path):
    led = HoldoutLedger(tmp_path / "l.jsonl")
    p = _policy(rounds=2)
    for seed in (1, 2):
        evaluate(p, [make_run("h", bernoulli(0.97, 1500, seed))], ledger=led)
    rep = evaluate(p, [make_run("h", bernoulli(0.99, 1500, 3))], ledger=led)
    assert rep.verdict == Verdict.INCONCLUSIVE and "write new" in rep.checks[0].reason
    fresh = make_run("h", bernoulli(0.97, 1500, 4), ids=[f"new{i}" for i in range(1500)])
    assert evaluate(p, [fresh], ledger=led).verdict == Verdict.PASS
    assert led.benchmarks[1].generation == 2


def test_dropping_or_padding_items_does_not_reset_the_count(tmp_path):
    led = HoldoutLedger(tmp_path / "l.jsonl")
    evaluate(_policy(), [make_run("h", bernoulli(0.97, 1500, 1))], ledger=led)
    evaluate(_policy(), [make_run("h", bernoulli(0.97, 1400, 2))], ledger=led)
    assert led.benchmarks[0].used == 2 and len(led.benchmarks) == 1
    with pytest.raises(LedgerError, match="replace all items"):
        evaluate(_policy(), [make_run("h", bernoulli(0.97, 1600, 3))], ledger=led)
    with pytest.raises(LedgerError, match="fixed for the life"):
        evaluate(_policy(rounds=99), [make_run("h", bernoulli(0.97, 1500, 3))], ledger=led)


def test_tampering_is_detected(tmp_path):
    path = tmp_path / "l.jsonl"
    led = HoldoutLedger(path)
    for seed in (1, 2, 3):
        evaluate(_policy(), [make_run("h", bernoulli(0.97, 1500, seed))], ledger=led)
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:2] + lines[3:]) + "\n")
    with pytest.raises(LedgerError, match="chain broken"):
        HoldoutLedger(path)


def test_missing_ledger_or_missing_results_fail_closed(tmp_path):
    run = make_run("h", bernoulli(0.99, 1500))
    assert evaluate(_policy(), [run]).verdict == Verdict.FAIL
    led = HoldoutLedger(tmp_path / "l")
    assert evaluate(_policy(), [], ledger=led).verdict == Verdict.FAIL
    assert led.benchmarks == []


def test_policy_rejects_leaks_and_loosening(write):
    with pytest.raises(ValueError, match="publish scores"):
        Policy.model_validate(
            {
                "name": "p",
                "rules": [
                    {"id": "a", "eval": "h", "type": "threshold", "value": 0.8, "holdout": {}},
                    {"id": "b", "eval": "h", "type": "threshold", "value": 0.5},
                ],
            }
        )
    with pytest.raises(ValueError, match="finite-sample"):
        _policy(method="t")
    write(
        "org.yaml",
        "name: org\nrules:\n"
        "  - {id: h, eval: h, type: threshold, value: 0.8, locked: true, holdout: {rounds: 20}}\n"
        "  - {id: j, eval: j, type: threshold, value: 0.8, locked: true, judge: {min_labels: 200}}\n"
        "  - {id: s, eval: s, type: threshold, value: 0.8, locked: true, method: anytime}\n",
    )
    for override, msg in (
        ("{id: h, eval: h, type: threshold, value: 0.8, holdout: {rounds: 40}}", "holdout cannot"),
        (
            "{id: j, eval: j, type: threshold, value: 0.8, judge: {min_labels: 60}}",
            "label requirements lowered",
        ),
        ("{id: j, eval: j, type: threshold, value: 0.8, judge: null}", "judge correction cannot be removed"),
        ("{id: s, eval: s, type: threshold, value: 0.8, method: wilson}", "peeking"),
        ("{id: s, eval: s, type: threshold, value: 0.8, bounds: [0, 2]}", "bounds changed"),
    ):
        path = write("team.yaml", f"name: team\nextends: org.yaml\nrules:\n  - {override}\n")
        with pytest.raises(PolicyError, match=msg):
            load_policy(path)


def test_interim_looks_need_anytime_rules():
    run = make_run("e", bernoulli(0.97, 400))
    rule = {"id": "r", "eval": "e", "type": "threshold", "value": 0.85}
    fixed = Policy.model_validate({"name": "p", "rules": [rule]})
    with pytest.raises(PolicyError, match="complete results"):
        evaluate(fixed, [run], interim=True)
    anytime = Policy.model_validate({"name": "p", "rules": [rule | {"method": "anytime"}]})
    assert evaluate(anytime, [run], interim=True).verdict == Verdict.PASS


def test_cli_label_plan_and_holdout_flow(tmp_path, write):
    rng = np.random.default_rng(0)
    y = bernoulli(0.93, 1000)
    judge = np.where(y == 1, 1.0, (rng.random(1000) < 0.5).astype(float))
    write_jsonl(tmp_path / "judge.jsonl", [make_run("e", judge)])
    run = CliRunner().invoke
    plan = tmp_path / "labels.jsonl"
    args = ["label", "plan", str(tmp_path / "judge.jsonl"), "--eval", "e", "--budget", "150", "-o", str(plan)]
    assert run(main, args).exit_code == 0
    assert run(main, args).exit_code == 3  # never overwrites labels
    policy = write(
        "p.yaml", "name: p\nrules:\n  - {id: r, eval: e, type: threshold, value: 0.85, judge: {}}\n"
    )
    gate = ["gate", "-p", str(policy), "-c", str(tmp_path / "judge.jsonl"), "--labels", str(plan)]
    res = run(main, gate)
    assert res.exit_code == 3 and "no label yet" in res.output
    rows = [json.loads(line) for line in plan.read_text().splitlines()]
    assert len(rows) == 150 and "score" not in rows[0]
    for r in rows:
        r["label"] = y[int(r["sample_id"][1:])]
    plan.write_text("\n".join(map(json.dumps, rows)))
    res = run(main, gate)
    assert res.exit_code == 0, res.output
    assert "corrected with 150 human labels" in res.output

    write_jsonl(tmp_path / "h.jsonl", [make_run("h", bernoulli(0.9, 800))])
    policy = write(
        "h.yaml", "name: h\nrules:\n  - {id: s, eval: h, type: threshold, value: 0.89, holdout: {}}\n"
    )
    led, audit, js = (str(tmp_path / n) for n in ("led.jsonl", "audit.json", "out.json"))
    args = ["gate", "-p", str(policy), "-c", str(tmp_path / "h.jsonl"), "--json", js, "--audit", audit]
    res = run(main, [*args, "--ledger", led])
    assert res.exit_code == 2, res.output
    assert json.loads(open(js).read())["checks"][0]["estimate"] is None
    assert json.loads(open(audit).read())["checks"][0]["estimate"]["n"] == 800
    res = run(main, ["holdout", "status", led])
    assert "1/50 rounds used, 0 passed" in res.output
