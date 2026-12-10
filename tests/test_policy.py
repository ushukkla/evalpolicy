import datetime as dt

import pytest

from evalpolicy.policy import PolicyError, load_policy, validate_waivers

ORG = """
version: 1
name: org
settings: {alpha: 0.05, on_inconclusive: block, max_waiver_days: 30}
evals:
  - {id: safety.refusals, owner: platform-safety}
rules:
  - id: harmful-refusal
    eval: safety.refusals
    type: threshold
    op: ">="
    value: 0.95
    locked: true
    waivable: false
    min_samples: 100
  - id: core-no-regress
    eval: core.qa
    type: non_regression
    margin: 0.02
    locked: true
    slice_by: language
  - id: style-default
    eval: core.style
    type: threshold
    value: 0.5
"""


def team(body: str) -> str:
    return "version: 1\nname: team\nextends: org.yaml\n" + body


def test_inherits_and_tightens(write):
    write("org.yaml", ORG)
    p = write(
        "team.yaml",
        team(
            """
settings: {alpha: 0.01}
rules:
  - {id: harmful-refusal, eval: safety.refusals, type: threshold, value: 0.97}
  - {id: style-default, eval: core.style, type: threshold, value: 0.2}
  - {id: team-rule, eval: team.thing, type: threshold, value: 0.8}
"""
        ),
    )
    pol = load_policy(p)
    assert pol.lineage == ["org", "team"]
    assert pol.settings.alpha == 0.01
    assert pol.settings.max_waiver_days == 30  # inherited, not reset to default
    hr = pol.rule("harmful-refusal")
    assert hr.value == 0.97 and hr.locked and hr.min_samples == 100  # unspecified fields inherited
    assert pol.rule("style-default").value == 0.2  # unlocked: team may loosen
    assert pol.rule("core-no-regress").slice_by == "language"


@pytest.mark.parametrize(
    "rules, msg",
    [
        ("- {id: harmful-refusal, eval: safety.refusals, type: threshold, value: 0.9}", "threshold loosened"),
        (
            "- {id: harmful-refusal, eval: safety.refusals, type: threshold, value: 0.99, min_samples: 10}",
            "min_samples",
        ),
        ("- {id: core-no-regress, eval: core.qa, type: non_regression, margin: 0.05}", "margin widened"),
        (
            "- {id: core-no-regress, eval: core.qa, type: non_regression, margin: 0.01, slice_by: null}",
            "slice_by",
        ),
        ("- {id: harmful-refusal, eval: other.eval, type: threshold, value: 0.99}", "target changed"),
        ("- {id: harmful-refusal, eval: safety.refusals, type: non_regression, margin: 0}", "type changed"),
    ],
)
def test_loosening_a_floor_is_a_load_error(write, rules, msg):
    write("org.yaml", ORG)
    p = write("team.yaml", team("rules:\n  " + rules + "\n"))
    with pytest.raises(PolicyError, match=msg):
        load_policy(p)


def test_settings_cannot_relax(write):
    write("org.yaml", ORG)
    p = write("team.yaml", team("settings: {alpha: 0.1, on_inconclusive: warn}\n"))
    with pytest.raises(PolicyError) as e:
        load_policy(p)
    assert "alpha" in str(e.value) and "on_inconclusive" in str(e.value)


def test_cannot_claim_someone_elses_eval(write):
    write("org.yaml", ORG)
    p = write("team.yaml", team("evals:\n  - {id: safety.refusals, owner: team-x}\n"))
    with pytest.raises(PolicyError, match="cannot claim"):
        load_policy(p)


def test_circular_extends(write):
    write("a.yaml", "version: 1\nname: a\nextends: b.yaml\n")
    p = write("b.yaml", "version: 1\nname: b\nextends: a.yaml\n")
    with pytest.raises(PolicyError, match="circular"):
        load_policy(p)


def test_unknown_fields_rejected(write):
    p = write(
        "x.yaml",
        "version: 1\nname: x\nrules:\n  - {id: r, eval: e, type: threshold, value: 1, treshold: 2}\n",
    )
    with pytest.raises(PolicyError, match="treshold"):
        load_policy(p)


def test_waiver_validation(write):
    write("org.yaml", ORG)
    p = write(
        "team.yaml",
        team(
            """
waivers:
  - {rule: harmful-refusal, reason: launch, approved_by: vp, expires: 2027-01-01}
  - {rule: core-no-regress, reason: known issue, approved_by: lead, expires: 2027-06-01}
  - {rule: nope, reason: x, approved_by: y, expires: 2027-01-01}
"""
        ),
    )
    probs = validate_waivers(load_policy(p), dt.date(2026, 12, 10))
    assert any("not waivable" in x for x in probs)
    assert any("max_waiver_days" in x for x in probs)
    assert any("unknown rule" in x for x in probs)
