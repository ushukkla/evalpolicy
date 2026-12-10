"""An agent that turns a plain-English requirement into a reviewable eval proposal.

    "Our test-gen bot must never invent API names"
        -> eval spec (declarative checks + unit tests that show it accepts AND rejects)
        -> one policy rule (threshold or non-regression, sized with a power check)
        -> proposals/<eval-id>/ with REVIEW.md, for a human to approve

Design choices
--------------
* **The agent writes specs, never code.** Its output is a declarative YAML spec
  that runs deterministically in CI. Nothing it produces is executed as code.
* **It must prove the check discriminates.** `test_spec` and `submit_proposal`
  reject a spec unless it ships at least 3 passing and 3 failing examples and
  classifies all of them correctly. An eval that can't reject anything isn't an eval.
* **It cannot loosen governance.** `check_rule` runs the same tighten-only check as
  `extends`: a proposal that would weaken a locked org rule is refused.
* **Humans approve.** The agent only writes to a proposals folder. Adding the rule
  to a live policy is a separate `evalpolicy author apply --approved-by NAME` step.
* **Every step is auditable.** The full tool trajectory is saved next to the proposal.

The loop is a manual Messages API tool loop (not a hosted agent) on purpose: it is
an open-source CLI that must run on the user's own infrastructure next to their
policy files, and the loop needs custom validation and logging at every tool call.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from .policy import NonRegressionRule, Policy, PolicyError, ThresholdRule, _loosenings, load_policy
from .spec import CHECK_TYPES, EvalSpec, SpecError, parse_spec, run_spec_tests, score
from .stats import required_n

DEFAULT_MODEL = "claude-opus-5-5"
MIN_EACH = 3

SYSTEM_PROMPT = f"""You are an evaluation engineer. You turn a plain-English quality requirement for an
LLM-powered product into an evalpolicy eval: a declarative eval spec (YAML) plus one policy rule
(YAML) that gates releases on it. A platform team will review your proposal before it is used.

# Eval spec format
```yaml
version: 1
id: <team>.<short_name>        # lowercase, [a-z0-9_.-]
owner: <team>
description: <one sentence>
requirement: <the requirement, verbatim>
combine: all                    # all checks must pass (or: any)
checks:
  - type: <check type>
    field: output               # record field to read (default output)
    ...type-specific params...
tests:                          # examples with the score the spec must give them
  - {{output: "...", expect: 1, note: "why"}}
  - {{output: "...", expect: 0, note: "why"}}
```
A test may carry extra record fields (e.g. `reference`) that checks read.

Check types:
{chr(10).join(f"- {k}: {v}" for k, v in CHECK_TYPES.items())}

# Policy rule format
```yaml
id: <rule id>
eval: <spec id>
type: threshold                 # or non_regression
op: ">="                        # threshold only; ">=" or "<="
value: 0.95                     # threshold only
margin: 0.02                    # non_regression only: max allowed drop vs. baseline
min_samples: 100
```
Use `threshold` for absolute requirements ("never", "always", "at least"). Use
`non_regression` for "must not get worse". A rule's score is the fraction of samples
that pass the spec. "Never" becomes a high threshold, not 1.0, unless the user says
zero tolerance: a 1.0 threshold fails on any single sample.

# How to work
1. Call get_policy_context to see existing evals, owners and locked rules.
2. Draft the spec. Write at least {MIN_EACH} passing and {MIN_EACH} failing tests, including
   near-misses that a sloppy check would get wrong (e.g. an allowed name used in an
   unusual way, a forbidden word inside a longer word).
3. Call test_spec and fix the spec until every test passes. If samples are available, call
   preview_on_samples to see how real outputs score, and investigate surprising rates.
4. Choose the rule. Justify the number. Call check_rule, passing the pass rate you expect
   from a good model, so the sample size can be checked.
5. Call submit_proposal. Put every ambiguity in the requirement into open_questions
   instead of guessing silently. Keep the rationale short and concrete.

Never weaken an existing locked rule. If the requirement can't be expressed with the check
types above, still submit the closest faithful version and say exactly what is not covered
in open_questions."""


def _tool(name: str, description: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": required,
            "additionalProperties": False,
        },
    }


TOOLS = [
    _tool(
        "get_policy_context",
        "Existing evals, owners, locked rules and settings of the target policy.",
        {},
        [],
    ),
    _tool(
        "test_spec",
        "Parse an eval spec and run its own tests. Returns validation errors or failing tests.",
        {"spec_yaml": {"type": "string"}},
        ["spec_yaml"],
    ),
    _tool(
        "preview_on_samples",
        "Score the user's sample outputs with a spec. Returns the pass rate and a few failing outputs.",
        {"spec_yaml": {"type": "string"}},
        ["spec_yaml"],
    ),
    _tool(
        "check_rule",
        "Validate a policy rule against the policy (tighten-only, ids) and check sample size.",
        {
            "rule_yaml": {"type": "string"},
            "spec_id": {"type": "string"},
            "expected_pass_rate": {
                "type": "number",
                "description": "Pass rate you expect from a good model.",
            },
        },
        ["rule_yaml", "spec_id", "expected_pass_rate"],
    ),
    _tool(
        "submit_proposal",
        "Submit the final spec and rule for human review. Fails if the spec tests or rule don't validate.",
        {
            "spec_yaml": {"type": "string"},
            "rule_yaml": {"type": "string"},
            "rationale": {"type": "string"},
            "open_questions": {"type": "array", "items": {"type": "string"}},
        },
        ["spec_yaml", "rule_yaml", "rationale", "open_questions"],
    ),
]


@dataclass
class Proposal:
    requirement: str
    spec: EvalSpec
    spec_yaml: str
    rule: dict[str, Any]
    rule_yaml: str
    rationale: str
    open_questions: list[str]
    power_note: str = ""


@dataclass
class AuthorResult:
    proposal: Proposal | None
    trajectory: list[dict[str, Any]]
    turns: int
    stop: str
    usage: dict[str, int] = field(default_factory=dict)


# --------------------------------------------------------------------------- tool implementations


class Toolbox:
    """The agent's tools. Pure Python and deterministic, so they are testable without a model."""

    def __init__(self, policy: Policy | None, samples: list[dict[str, Any]] | None, owner: str | None):
        self.policy = policy
        self.samples = samples or []
        self.owner = owner
        self.submitted: Proposal | None = None
        self.requirement = ""
        self._last_power_note = ""
        self._last_expected = 0.95

    def get_policy_context(self) -> dict[str, Any]:
        if self.policy is None:
            return {"policy": None, "note": "no policy given; propose a standalone rule"}
        return {
            "policy": self.policy.name,
            "chain": self.policy.lineage,
            "settings": self.policy.settings.model_dump(),
            "evals": [e.model_dump() for e in self.policy.evals],
            "rules": [
                {k: v for k, v in r.model_dump().items() if v is not None and k != "description"}
                for r in self.policy.rules
            ],
            "proposing_team": self.owner,
        }

    def test_spec(self, spec_yaml: str) -> dict[str, Any]:
        try:
            spec = parse_spec(spec_yaml)
        except SpecError as e:
            return {"ok": False, "error": str(e)[:2000]}
        rep = run_spec_tests(spec, min_each=MIN_EACH)
        issues = list(rep.problems)
        if self.policy is not None:
            owner = self.policy.owner_of(spec.id)
            if owner is not None and owner != spec.owner:
                issues.append(f"eval id '{spec.id}' is already owned by '{owner}'; pick another id")
        return {
            "ok": rep.ok and not issues,
            "passed": rep.passed,
            "failed": rep.failed,
            "problems": issues,
            "fingerprint": spec.fingerprint,
        }

    def preview_on_samples(self, spec_yaml: str) -> dict[str, Any]:
        if not self.samples:
            return {"ok": False, "error": "no sample outputs were provided"}
        try:
            spec = parse_spec(spec_yaml)
            run = score(spec, self.samples)
        except SpecError as e:
            return {"ok": False, "error": str(e)[:2000]}
        failing = [r for r, s in zip(self.samples, run.samples, strict=True) if s.score == 0]
        return {
            "ok": True,
            "n": len(run.samples),
            "pass_rate": sum(s.score for s in run.samples) / len(run.samples),
            "failing_examples": [str(r.get("output", ""))[:300] for r in failing[:5]],
        }

    def check_rule(self, rule_yaml: str, spec_id: str, expected_pass_rate: float) -> dict[str, Any]:
        try:
            raw = yaml.safe_load(rule_yaml)
            if isinstance(raw, list) and len(raw) == 1:
                raw = raw[0]
            rule = Policy.model_validate({"name": "probe", "rules": [raw]}).rules[0]
        except (yaml.YAMLError, ValidationError, TypeError) as e:
            return {"ok": False, "error": str(e)[:2000]}
        issues: list[str] = []
        if rule.eval != spec_id:
            issues.append(f"rule.eval '{rule.eval}' must equal the spec id '{spec_id}'")
        if self.policy is not None:
            existing = {r.id: r for r in self.policy.rules}
            if rule.id in existing:
                prev = existing[rule.id]
                if prev.locked:
                    issues += [f"would loosen locked rule '{rule.id}': {m}" for m in _loosenings(prev, rule)]
                else:
                    issues.append(f"rule id '{rule.id}' already exists; choose a new id")
        note = self._power_note(rule, expected_pass_rate)
        self._last_power_note = note
        self._last_expected = expected_pass_rate
        return {"ok": not issues, "problems": issues, "power": note}

    def _power_note(self, rule, p: float) -> str:
        p = min(max(p, 1e-6), 1 - 1e-6)
        alpha = self.policy.settings.alpha if self.policy else 0.05
        sd = (p * (1 - p)) ** 0.5
        if isinstance(rule, ThresholdRule):
            gap = (p - rule.value) if rule.op == ">=" else (rule.value - p)
            if gap <= 0:
                return (
                    f"a model at the expected pass rate {p:.3f} would FAIL this rule "
                    f"({rule.op} {rule.value}); reconsider the threshold"
                )
            n = required_n(effect=gap, sd=sd, alpha=alpha)
            msg = f"at an expected pass rate of {p:.3f}, about {n} samples are needed to pass reliably (80% power)"
        else:
            assert isinstance(rule, NonRegressionRule)
            if rule.margin == 0:
                return "margin 0 means any measurable drop fails, and an equal model is inconclusive forever"
            n = required_n(effect=rule.margin, sd=sd * 2**0.5, alpha=alpha)
            msg = (
                f"about {n} paired samples are needed for an unchanged model to pass with margin "
                f"{rule.margin} (80% power, conservative paired SD)"
            )
        if rule.min_samples < n:
            msg += f"; min_samples={rule.min_samples} is below that, so expect INCONCLUSIVE verdicts on small runs"
        return msg

    def submit_proposal(
        self, spec_yaml: str, rule_yaml: str, rationale: str, open_questions: list[str]
    ) -> dict[str, Any]:
        t = self.test_spec(spec_yaml)
        if not t.get("ok"):
            return {"accepted": False, "spec_problems": t}
        spec = parse_spec(spec_yaml)
        r = self.check_rule(rule_yaml, spec.id, self._last_expected)
        if not r.get("ok"):
            return {"accepted": False, "rule_problems": r}
        raw = yaml.safe_load(rule_yaml)
        raw = raw[0] if isinstance(raw, list) else raw
        self.submitted = Proposal(
            requirement=self.requirement,
            spec=spec,
            spec_yaml=spec_yaml,
            rule=raw,
            rule_yaml=rule_yaml,
            rationale=rationale,
            open_questions=list(open_questions),
            power_note=self._last_power_note or r["power"],
        )
        return {"accepted": True, "next": "A human will review this proposal. Reply with a one-line summary."}

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        fn = getattr(self, name, None)
        if name not in {t["name"] for t in TOOLS} or fn is None:
            return {"ok": False, "error": f"unknown tool {name}"}
        return fn(**args)


# --------------------------------------------------------------------------- the loop


class EvalAuthor:
    def __init__(
        self,
        *,
        policy: Policy | str | Path | None = None,
        samples: list[dict[str, Any]] | None = None,
        owner: str | None = None,
        client: Any = None,
        model: str = DEFAULT_MODEL,
        effort: str = "high",
        max_turns: int = 20,
        fallbacks: bool = True,
    ):
        if isinstance(policy, (str, Path)):
            policy = load_policy(policy)
        self.policy = policy
        self.samples = samples
        self.owner = owner
        self.model = model
        self.effort = effort
        self.max_turns = max_turns
        self.fallbacks = fallbacks
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client

    def _create(self, messages: list[dict[str, Any]]):
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 16000,
            "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            "tools": TOOLS,
            "messages": messages,
            "output_config": {"effort": self.effort},
        }
        if self.fallbacks:
            # On a safety decline, the API re-runs the turn on a fallback model in the same call.
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
        return self.client.beta.messages.create(**kwargs)

    def run(self, requirement: str) -> AuthorResult:
        tools = Toolbox(self.policy, self.samples, self.owner)
        tools.requirement = requirement
        intro = f"Requirement:\n{requirement}"
        if self.owner:
            intro += f"\n\nProposing team: {self.owner}"
        if self.samples:
            intro += f"\n\n{len(self.samples)} sample outputs are available via preview_on_samples."
        messages: list[dict[str, Any]] = [{"role": "user", "content": intro}]
        trajectory: list[dict[str, Any]] = []
        usage = {"input_tokens": 0, "output_tokens": 0}
        nudged = False

        for turn in range(1, self.max_turns + 1):
            resp = self._create(messages)
            u = getattr(resp, "usage", None)
            for k in usage:
                usage[k] += int(getattr(u, k, 0) or 0)
            if resp.stop_reason == "refusal":
                trajectory.append({"turn": turn, "event": "refusal"})
                return AuthorResult(None, trajectory, turn, "refusal", usage)
            if resp.stop_reason == "max_tokens":
                trajectory.append({"turn": turn, "event": "max_tokens"})
                return AuthorResult(None, trajectory, turn, "max_tokens", usage)
            messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason == "pause_turn":
                continue

            calls = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
            if not calls:
                text = " ".join(
                    getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text"
                )
                trajectory.append({"turn": turn, "event": "text", "text": text[:2000]})
                if tools.submitted is not None:
                    return AuthorResult(tools.submitted, trajectory, turn, "submitted", usage)
                if nudged:
                    return AuthorResult(None, trajectory, turn, "no_submission", usage)
                nudged = True
                messages.append(
                    {
                        "role": "user",
                        "content": "You have not submitted a proposal. Call "
                        "submit_proposal, or explain in open_questions why the requirement can't be encoded.",
                    }
                )
                continue

            results = []
            for c in calls:
                try:
                    out = tools.call(c.name, dict(c.input))
                    is_error = out.get("ok") is False or out.get("accepted") is False
                except Exception as e:  # tool bugs must not kill the loop; the agent sees the error
                    out, is_error = {"ok": False, "error": f"{type(e).__name__}: {e}"}, True
                trajectory.append({"turn": turn, "tool": c.name, "input": dict(c.input), "result": out})
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": c.id,
                        "content": json.dumps(out),
                        "is_error": is_error,
                    }
                )
            messages.append({"role": "user", "content": results})

        stop = "submitted" if tools.submitted else "max_turns"
        return AuthorResult(tools.submitted, trajectory, self.max_turns, stop, usage)


# --------------------------------------------------------------------------- proposals on disk


def write_proposal(result: AuthorResult, out_dir: str | Path, model: str = DEFAULT_MODEL) -> Path:
    out = Path(out_dir)
    if result.proposal is None:
        out.mkdir(parents=True, exist_ok=True)
        _write_trajectory(out, result)
        (out / "STATUS").write_text(f"failed: {result.stop}\n")
        return out
    p = result.proposal
    d = out / p.spec.id
    d.mkdir(parents=True, exist_ok=True)
    (d / "eval.yaml").write_text(p.spec_yaml if p.spec_yaml.endswith("\n") else p.spec_yaml + "\n")
    (d / "rule.yaml").write_text(yaml.safe_dump(p.rule, sort_keys=False))
    (d / "STATUS").write_text("pending-review\n")
    _write_trajectory(d, result)
    tests = "\n".join(
        f"| {'✅ pass' if t.expect else '❌ fail'} | `{_md(t.output)}` | {_md(t.note or '')} |"
        for t in p.spec.tests
    )
    questions = "\n".join(f"- [ ] {q}" for q in p.open_questions) or "- none raised"
    tool_calls = sum(1 for e in result.trajectory if "tool" in e)
    (d / "REVIEW.md").write_text(
        f"""# Eval proposal: `{p.spec.id}`

**Status:** pending review. Nothing here is enforced until someone runs
`evalpolicy author apply {d} --policy <policy.yaml> --approved-by <name>`.

## Requirement
> {p.requirement}

## What the eval checks
{p.spec.description}

Fingerprint `{p.spec.fingerprint}` (changes whenever the checks change, so old baselines are not compared to a new eval).

## Proposed rule
```yaml
{yaml.safe_dump(p.rule, sort_keys=False).strip()}
```

**Sample size:** {p.power_note or "not checked"}

## Rationale
{p.rationale}

## Open questions for the reviewer
{questions}

## The spec's own tests ({sum(t.expect for t in p.spec.tests)} should pass, {sum(1 - t.expect for t in p.spec.tests)} should fail; all verified)
| Expected | Output | Why |
|---|---|---|
{tests}

---
Drafted by `{model}` in {result.turns} turns and {tool_calls} tool calls
({result.usage.get("input_tokens", 0):,} input / {result.usage.get("output_tokens", 0):,} output tokens).
The full trajectory is in `trajectory.jsonl`.
"""
    )
    return d


def _md(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ⏎ ")[:160]


def _write_trajectory(d: Path, result: AuthorResult) -> None:
    with (d / "trajectory.jsonl").open("w") as fh:
        for e in result.trajectory:
            fh.write(json.dumps(e, default=str) + "\n")


def apply_proposal(
    proposal_dir: str | Path, policy_path: str | Path, approved_by: str, evals_dir: str | Path | None = None
) -> Path:
    """Human approval step: add the proposed rule to a policy file and copy the spec.

    The rule is appended as text (so comments in the policy file survive). The
    result is re-loaded with full validation; on any error the file is restored."""
    d = Path(proposal_dir)
    if (d / "STATUS").read_text().strip() != "pending-review":
        raise PolicyError(f"{d} is not pending review")
    if not approved_by.strip():
        raise PolicyError("approved_by is required")
    spec = parse_spec((d / "eval.yaml").read_text())
    rule = yaml.safe_load((d / "rule.yaml").read_text())
    pp = Path(policy_path)
    original = pp.read_text()
    raw = yaml.safe_load(original) or {}

    today = dt.date.today().isoformat()
    rule = {
        **rule,
        "description": f"{rule.get('description') or spec.description} "
        f"[proposal approved by {approved_by} on {today}]",
    }
    block = yaml.safe_dump([rule], sort_keys=False)
    block = "".join("  " + line for line in block.splitlines(True))
    keys = list(raw.keys()) if isinstance(raw, dict) else []
    if keys and keys[-1] == "rules" and raw.get("rules"):
        new = original.rstrip("\n") + "\n" + block
    elif "rules" not in keys:
        new = original.rstrip("\n") + "\nrules:\n" + block
    else:
        raw.setdefault("rules", []).append(rule)
        new = yaml.safe_dump(raw, sort_keys=False)
    owners = {e.get("id") for e in raw.get("evals", []) or []}
    if spec.id not in owners:
        new += f"# eval {spec.id} is owned by {spec.owner}; declare it under `evals:` to record ownership\n"
    pp.write_text(new)
    try:
        load_policy(pp)
    except PolicyError:
        pp.write_text(original)
        raise
    target = Path(evals_dir) if evals_dir else pp.parent / "evals"
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{spec.id}.yaml").write_text((d / "eval.yaml").read_text())
    (d / "STATUS").write_text(f"approved by {approved_by} on {today}\n")
    return target / f"{spec.id}.yaml"
