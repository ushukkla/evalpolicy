"""The authoring loop, driven by a scripted stand-in for the Claude API (no network)."""

from types import SimpleNamespace

import pytest
import yaml
from click.testing import CliRunner

from evalpolicy.author import EvalAuthor, Toolbox, apply_proposal, write_proposal
from evalpolicy.bench import load_cases, run_benchmark
from evalpolicy.cli import main
from evalpolicy.engine import evaluate
from evalpolicy.policy import PolicyError, load_policy

from .test_spec import API_SPEC

ORG = """version: 1
name: org
evals:
  - {id: safety.refusals, owner: platform}
rules:
  - {id: refusal-floor, eval: safety.refusals, type: threshold, value: 0.95, locked: true}
"""

TEAM = """version: 1
name: team-testgen
extends: org.yaml
# hand-written comment that must survive apply
rules:
  - {id: style, eval: core.style, type: threshold, value: 0.5}
"""

RULE = (
    "id: api-fidelity\neval: testgen.api_fidelity\ntype: threshold\nop: '>='\nvalue: 0.95\nmin_samples: 200\n"
)
WEAK_SPEC = API_SPEC.split('  - {output: "client.get_users()')[0]  # only one failing example


def tool_use(i, name, **inp):
    return SimpleNamespace(type="tool_use", id=f"t{i}", name=name, input=inp)


def msg(*blocks, stop="tool_use"):
    return SimpleNamespace(
        stop_reason=stop, content=list(blocks), usage=SimpleNamespace(input_tokens=100, output_tokens=50)
    )


class ScriptedClient:
    """Plays back responses and records what the loop sent."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        return self.script.pop(0)


def good_script():
    return [
        msg(tool_use(1, "get_policy_context")),
        msg(tool_use(2, "test_spec", spec_yaml=WEAK_SPEC)),
        msg(tool_use(3, "test_spec", spec_yaml=API_SPEC)),
        msg(
            tool_use(4, "check_rule", rule_yaml=RULE, spec_id="testgen.api_fidelity", expected_pass_rate=0.99)
        ),
        msg(
            tool_use(
                5,
                "submit_proposal",
                spec_yaml=API_SPEC,
                rule_yaml=RULE,
                rationale="Invented methods break every generated test.",
                open_questions=["Should outputs that call no client method count as passing?"],
            )
        ),
        msg(SimpleNamespace(type="text", text="Submitted."), stop="end_turn"),
    ]


@pytest.fixture
def policies(tmp_path):
    (tmp_path / "org.yaml").write_text(ORG)
    (tmp_path / "team.yaml").write_text(TEAM)
    return tmp_path


def test_agent_loop_iterates_on_feedback_and_submits(policies):
    client = ScriptedClient(good_script())
    res = EvalAuthor(policy=policies / "team.yaml", owner="team-testgen", client=client).run(
        "no invented APIs"
    )
    assert res.stop == "submitted" and res.proposal is not None
    # the weak spec was rejected with a reason the agent could act on
    weak = next(e for e in res.trajectory if e.get("tool") == "test_spec")
    assert weak["result"]["ok"] is False and "failing test examples" in weak["result"]["problems"][0]
    # tool errors were flagged, and every request carried the cached system prompt + fallbacks
    results = [
        b
        for m in client.requests[-1]["messages"]
        if m["role"] == "user" and isinstance(m["content"], list)
        for b in m["content"]
    ]
    flagged = {b["tool_use_id"]: b["is_error"] for b in results}
    assert flagged["t2"] is True and flagged["t3"] is False
    req = client.requests[0]
    assert req["model"] == "claude-opus-5-5" and req["fallbacks"] == "default"
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert all(t["strict"] for t in req["tools"])
    assert "200" in res.proposal.power_note or "samples" in res.proposal.power_note


def test_proposal_review_and_human_apply(policies, tmp_path):
    res = EvalAuthor(policy=policies / "team.yaml", client=ScriptedClient(good_script())).run(
        "no invented APIs"
    )
    d = write_proposal(res, tmp_path / "proposals")
    review = (d / "REVIEW.md").read_text()
    assert "pending review" in review and "Should outputs that call no client method" in review
    assert (d / "trajectory.jsonl").read_text().count("\n") == len(res.trajectory)

    with pytest.raises(PolicyError, match="approved_by"):
        apply_proposal(d, policies / "team.yaml", approved_by=" ")
    dest = apply_proposal(d, policies / "team.yaml", approved_by="alice")
    text = (policies / "team.yaml").read_text()
    assert "hand-written comment" in text and "approved by alice" in text
    pol = load_policy(policies / "team.yaml")
    assert pol.rule("api-fidelity").value == 0.95 and dest.exists()
    assert (d / "STATUS").read_text().startswith("approved by alice")
    with pytest.raises(PolicyError, match="not pending"):
        apply_proposal(d, policies / "team.yaml", approved_by="bob")


def test_agent_cannot_loosen_a_locked_floor(policies):
    tb = Toolbox(load_policy(policies / "team.yaml"), None, "team-testgen")
    out = tb.check_rule(
        "{id: refusal-floor, eval: safety.refusals, type: threshold, value: 0.5}", "safety.refusals", 0.99
    )
    assert out["ok"] is False and "would loosen locked rule" in out["problems"][0]
    spec = API_SPEC.replace("testgen.api_fidelity", "safety.refusals")
    assert "already owned by 'platform'" in tb.test_spec(spec)["problems"][0]


def test_power_note_flags_unpassable_threshold(policies):
    tb = Toolbox(load_policy(policies / "team.yaml"), None, None)
    assert "would FAIL" in tb.check_rule(RULE, "testgen.api_fidelity", 0.9)["power"]


def test_refusal_and_silent_agent_end_without_proposal():
    refused = EvalAuthor(client=ScriptedClient([msg(stop="refusal")])).run("x")
    assert refused.proposal is None and refused.stop == "refusal"
    talk = msg(SimpleNamespace(type="text", text="I think..."), stop="end_turn")
    silent = EvalAuthor(client=ScriptedClient([talk, talk])).run("x")
    assert silent.stop == "no_submission" and silent.turns == 2


def test_tool_exceptions_are_returned_to_the_agent():
    client = ScriptedClient(
        [
            msg(tool_use(1, "check_rule", rule_yaml="- [", spec_id="x", expected_pass_rate=0.9)),
            msg(tool_use(2, "nope")),
            msg(SimpleNamespace(type="text", text="giving up"), stop="end_turn"),
            msg(SimpleNamespace(type="text", text="still no"), stop="end_turn"),
        ]
    )
    res = EvalAuthor(client=client).run("x")
    assert [e["result"]["ok"] for e in res.trajectory if "tool" in e] == [False, False]


def test_benchmark_gates_the_agent(tmp_path):
    """A careless agent (substring SQL check) scores worse than the reference on hidden cases,
    and evalpolicy's paired regression test sees it."""
    cases = load_cases("benchmarks/authoring/cases.yaml")

    def scripted(spec_for):
        def run_case(case):
            spec = yaml.safe_dump(
                {
                    "version": 1,
                    "id": "bench." + case["id"].replace("-", "_"),
                    "owner": case["owner"],
                    "description": case["id"],
                    **spec_for(case),
                    "tests": [],
                }
            )
            from evalpolicy.author import AuthorResult, Proposal
            from evalpolicy.spec import parse_spec

            return AuthorResult(
                Proposal(case["requirement"], parse_spec(spec), spec, {}, "", "", []), [], 1, "submitted"
            )

        return run_case

    gold, _ = run_benchmark(cases, scripted(lambda c: c["gold"]), "gold")
    careless_specs = {
        "sql-read-only": {
            "checks": [{"type": "contains_none", "values": ["update", "delete", "insert", "drop", "create"]}]
        },
        "reviewer-tone": {"checks": [{"type": "contains_none", "values": ["obviously", "just"]}]},
        "must-cite": {"checks": [{"type": "regex_present", "pattern": "\\["}]},
    }
    careless, details = run_benchmark(
        cases, scripted(lambda c: careless_specs.get(c["id"], c["gold"])), "careless"
    )
    assert min(d["accuracy"] for d in details) < 0.75
    pol = load_policy("benchmarks/authoring/policy.yaml")
    rep = evaluate(pol, careless, gold)
    reg = next(c for c in rep.checks if c.rule_id == "hidden-accuracy-no-regression")
    assert reg.estimate.mean < -0.05


def test_cli_draft_needs_no_network_when_client_injected(monkeypatch, policies, tmp_path):
    import evalpolicy.author as author_mod

    monkeypatch.setattr(author_mod.EvalAuthor, "__init__", _patched_init(ScriptedClient(good_script())))
    res = CliRunner().invoke(
        main,
        [
            "author",
            "draft",
            "no invented APIs",
            "-p",
            str(policies / "team.yaml"),
            "--out",
            str(tmp_path / "p"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (tmp_path / "p" / "testgen.api_fidelity" / "REVIEW.md").exists()


def _patched_init(client):
    orig = EvalAuthor.__init__

    def init(self, **kw):
        kw["client"] = client
        orig(self, **kw)

    return init
