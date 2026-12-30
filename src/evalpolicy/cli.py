"""Command line: ``evalpolicy gate | validate | runs | power``.

Exit codes for ``gate``: 0 pass, 1 fail, 2 inconclusive (blocking), 3 usage/config error.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import click

from . import __version__
from .adapters import load_runs
from .engine import evaluate
from .labels import attach_labels, read_labels
from .policy import PolicyError, load_policy, validate_waivers
from .report import to_markdown, to_text
from .reuse import HoldoutLedger, LedgerError, wear
from .stats import required_n

EXIT_CONFIG = 3


def _die(msg: str) -> None:
    click.echo(f"evalpolicy: {msg}", err=True)
    sys.exit(EXIT_CONFIG)


@click.group()
@click.version_option(__version__)
def main() -> None:
    """Policy-as-code for evals: teams own the evals, the platform owns the gate."""


@main.command()
@click.option("-p", "--policy", "policy_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option(
    "-c",
    "--candidate",
    multiple=True,
    required=True,
    type=click.Path(exists=True),
    help="Result files or directories for the model under test (repeatable).",
)
@click.option(
    "-b",
    "--baseline",
    multiple=True,
    type=click.Path(exists=True),
    help="Result files or directories for the reference model (repeatable).",
)
@click.option("--adapter", default=None, help="Force one adapter instead of auto-detecting.")
@click.option("--json", "json_out", type=click.Path(dir_okay=False), help="Write the full report as JSON.")
@click.option(
    "--markdown", "md_out", type=click.Path(dir_okay=False), help="Write a Markdown report (PR comment)."
)
@click.option("--today", type=click.DateTime(["%Y-%m-%d"]), help="Override today's date (waiver expiry).")
@click.option(
    "--labels",
    type=click.Path(exists=True, dir_okay=False),
    help="Human labels for the candidate (rules with `judge:`).",
)
@click.option(
    "--baseline-labels", type=click.Path(exists=True, dir_okay=False), help="Human labels for the baseline."
)
@click.option(
    "--ledger",
    "ledger_path",
    type=click.Path(dir_okay=False),
    help="Reuse ledger (rules with `holdout:`). Created if missing; keep it between runs.",
)
@click.option(
    "--audit",
    type=click.Path(dir_okay=False),
    help="Write the unsealed report, including holdout numbers. Keep it away from model developers.",
)
@click.option(
    "--interim", is_flag=True, help="Results are partial. Needs every rule to use `method: anytime`."
)
def gate(
    policy_path,
    candidate,
    baseline,
    adapter,
    json_out,
    md_out,
    today,
    labels,
    baseline_labels,
    ledger_path,
    audit,
    interim,
):
    """Decide whether the candidate may ship under POLICY."""
    try:
        policy = load_policy(policy_path)
        cand = load_runs(*candidate, adapter=adapter)
        base = load_runs(*baseline, adapter=adapter) if baseline else None
        if labels:
            cand = attach_labels(cand, read_labels(labels))
        if baseline_labels:
            if base is None:
                _die("--baseline-labels needs --baseline")
            base = attach_labels(base, read_labels(baseline_labels))
        report = evaluate(
            policy,
            cand,
            base,
            today=today.date() if today else None,
            ledger=HoldoutLedger(ledger_path) if ledger_path else None,
            interim=interim,
        )
    except (PolicyError, ValueError, FileNotFoundError, ImportError) as e:
        _die(str(e))
    click.echo(to_text(report))
    if json_out:
        Path(json_out).write_text(json.dumps(report.to_dict(), indent=2))
    if md_out:
        Path(md_out).write_text(to_markdown(report))
    if audit:
        Path(audit).write_text(json.dumps(report.to_dict(unseal=True), indent=2))
    sys.exit(report.exit_code)


@main.command()
@click.option("-p", "--policy", "policy_path", required=True, type=click.Path(exists=True, dir_okay=False))
def validate(policy_path):
    """Load POLICY (resolving `extends`) and print the effective rules."""
    try:
        policy = load_policy(policy_path)
    except PolicyError as e:
        _die(str(e))
    click.echo(f"policy {policy.name}  (chain: {' -> '.join(policy.lineage)})")
    s = policy.settings
    click.echo(f"  alpha={s.alpha}  on_inconclusive={s.on_inconclusive}  max_waiver_days={s.max_waiver_days}")
    for r in policy.rules:
        lock = "locked" if r.locked else "      "
        if r.type == "threshold":
            req = f"{r.metric or '<metric>'} {r.op} {r.value}"
        else:
            req = f"no regression beyond {r.margin}"
        extra = f" slice_by={r.slice_by}" if r.slice_by else ""
        extra += " anytime" if r.anytime else ""
        extra += f" judge(min_labels={r.judge.min_labels})" if r.judge else ""
        extra += f" holdout(rounds={r.holdout.rounds})" if r.holdout else ""
        click.echo(f"  [{lock}] {r.id:<28} {r.eval:<28} {req}{extra}")
    for w in validate_waivers(policy, dt.date.today()):
        click.echo(f"  WARNING {w}")


@main.command()
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--adapter", default=None)
def runs(paths, adapter):
    """List the eval runs evalpolicy recognises under PATHS."""
    try:
        found = load_runs(*paths, adapter=adapter)
    except (ValueError, FileNotFoundError, ImportError) as e:
        _die(str(e))
    for r in found:
        items = len(r.collapse_epochs())
        mean = sum(s.score for s in r.samples) / len(r.samples)
        click.echo(
            f"{r.eval_id:<30} {r.metric:<24} {r.model:<24} items={items:<6} mean={mean:.3f}  fp={r.fingerprint}"
        )


@main.command()
@click.argument("path", type=click.Path(exists=True))
@click.option(
    "--reward-key", default="reward", show_default=True, help="Logged training metric to compare against."
)
def ledger(path, reward_key):
    """Show a training run's gate ledger and which checkpoint to ship."""
    from .integrations.hf import best_by_metric, read_ledger, select_checkpoint

    rows = [r for r in read_ledger(path) if r.get("role") == "checkpoint"]
    if not rows:
        _die(f"no gated checkpoints in {path}")
    names = sorted({n for r in rows for n in r["checks"] if "[" not in n})
    click.echo(f"{'step':>6}  {'verdict':<12} {reward_key:>8}  " + "  ".join(f"{n[:22]:>22}" for n in names))
    for r in rows:
        rew = r.get("train", {}).get(reward_key)
        cells = []
        for n in names:
            c = r["checks"].get(n, {})
            est = c.get("estimate")
            mark = {"pass": " ", "fail": "!", "inconclusive": "?"}.get(c.get("verdict"), " ")
            cells.append(f"{(f'{est:+.3f}' if est is not None else '—') + mark:>22}")
        rew_s = f"{rew:8.3f}" if isinstance(rew, (int, float)) else f"{'—':>8}"
        click.echo(f"{r['step']:>6}  {r['verdict']:<12} {rew_s}  " + "  ".join(cells))
    click.echo(f"\ngate selects step: {select_checkpoint(rows)}   ('!' fail, '?' inconclusive)")
    click.echo(f"highest {reward_key}: step {best_by_metric(rows, reward_key)}")


@main.command()
@click.option(
    "--effect", required=True, type=float, help="Smallest difference you need to detect (e.g. 0.02)."
)
@click.option("--rate", type=float, help="Expected accuracy, for pass/fail metrics.")
@click.option("--sd", type=float, help="Per-item standard deviation (or of paired differences).")
@click.option("--alpha", default=0.05, show_default=True)
@click.option("--power", default=0.8, show_default=True)
@click.option("--design-effect", default=1.0, show_default=True, help="Variance inflation from clustering.")
def power(effect, rate, sd, alpha, power, design_effect):
    """How many items an eval needs before a gate can resolve EFFECT."""
    if sd is None:
        if rate is None:
            _die("give --sd or --rate")
        sd = (rate * (1 - rate)) ** 0.5
    n = required_n(effect=effect, sd=sd, alpha=alpha, power=power, design_effect=design_effect)
    click.echo(
        f"{n} items  (effect={effect}, sd={sd:.4f}, alpha={alpha}, power={power}, deff={design_effect})"
    )


# --------------------------------------------------------------------------- specs and the authoring agent


@main.group()
def spec():
    """Declarative eval specs."""


@spec.command("test")
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
def spec_test(path):
    """Run a spec's own tests (must include passing and failing examples)."""
    from .spec import SpecError, load_spec, run_spec_tests

    try:
        s = load_spec(path)
    except SpecError as e:
        _die(str(e))
    rep = run_spec_tests(s)
    click.echo(f"{s.id}  fingerprint={s.fingerprint}  {rep.passed}/{len(s.tests)} tests pass")
    for f in rep.failed:
        click.echo(f"  FAIL {json.dumps(f)}")
    for p in rep.problems:
        click.echo(f"  PROBLEM {p}")
    sys.exit(0 if rep.ok else 1)


@main.command()
@click.option("--spec", "spec_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--outputs",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="JSONL of {sample_id, output, ...} records.",
)
@click.option("--model", default="unknown", help="Model name if records don't carry one.")
@click.option("-o", "--out", required=True, type=click.Path(dir_okay=False), help="Write results JSONL here.")
def score(spec_path, outputs, model, out):
    """Score model outputs with a spec; the result can be gated with `evalpolicy gate`."""
    from .adapters.jsonl import write_jsonl
    from .spec import SpecError, load_spec, read_records
    from .spec import score as score_records

    try:
        s = load_spec(spec_path)
        run = score_records(s, read_records(outputs), model=model)
    except SpecError as e:
        _die(str(e))
    write_jsonl(out, [run])
    rate = sum(x.score for x in run.samples) / len(run.samples)
    click.echo(f"{s.id}: {len(run.samples)} samples, pass rate {rate:.3f} -> {out}")


@main.group()
def author():
    """Draft evals from plain-English requirements (agent), and approve them (human)."""


@author.command("draft")
@click.argument("requirement")
@click.option(
    "-p",
    "--policy",
    "policy_path",
    type=click.Path(exists=True, dir_okay=False),
    help="Policy the rule will join (for ownership and tighten-only checks).",
)
@click.option(
    "--samples", type=click.Path(exists=True, dir_okay=False), help="JSONL of real outputs to preview on."
)
@click.option("--owner", help="Proposing team.")
@click.option("--out", default="proposals", show_default=True, type=click.Path(file_okay=False))
@click.option("--model", default="claude-opus-5-5", show_default=True)
@click.option("--effort", default="high", show_default=True)
@click.option("--max-turns", default=20, show_default=True)
def author_draft(requirement, policy_path, samples, owner, out, model, effort, max_turns):
    """Have the agent draft an eval spec + policy rule for REQUIREMENT, for human review."""
    from .author import EvalAuthor, write_proposal
    from .spec import read_records

    agent = EvalAuthor(
        policy=policy_path,
        samples=read_records(samples) if samples else None,
        owner=owner,
        model=model,
        effort=effort,
        max_turns=max_turns,
    )
    result = agent.run(requirement)
    d = write_proposal(result, out, model=model)
    if result.proposal is None:
        click.echo(f"no proposal ({result.stop}); trajectory in {d}", err=True)
        sys.exit(1)
    click.echo(f"proposal written to {d} (review REVIEW.md, then `evalpolicy author apply`)")


@author.command("apply")
@click.argument("proposal_dir", type=click.Path(exists=True, file_okay=False))
@click.option("-p", "--policy", "policy_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--approved-by", required=True)
@click.option("--evals-dir", type=click.Path(file_okay=False))
def author_apply(proposal_dir, policy_path, approved_by, evals_dir):
    """Approve a proposal: add its rule to POLICY and copy its spec next to it."""
    from .author import apply_proposal

    try:
        dest = apply_proposal(proposal_dir, policy_path, approved_by, evals_dir)
    except PolicyError as e:
        _die(str(e))
    click.echo(f"rule added to {policy_path}; spec copied to {dest}")


@author.command("bench")
@click.option(
    "--cases",
    default="benchmarks/authoring/cases.yaml",
    show_default=True,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--out", required=True, type=click.Path(file_okay=False), help="Where to write results and proposals."
)
@click.option("--model", default="claude-opus-5-5", show_default=True)
@click.option("--effort", default="high", show_default=True)
@click.option(
    "--gold", is_flag=True, help="Use the reference specs instead of the agent (checks the benchmark)."
)
def author_bench(cases, out, model, effort, gold):
    """Run the authoring agent on the benchmark; gate the results with benchmarks/authoring/policy.yaml."""
    from .adapters.jsonl import write_jsonl
    from .author import AuthorResult, EvalAuthor, Proposal, write_proposal
    from .bench import gold_spec, load_cases, run_benchmark

    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)

    def run_case(case):
        if gold:
            s = gold_spec(case)
            return AuthorResult(Proposal(case["requirement"], s, "", {}, "", "gold", []), [], 0, "gold")
        res = EvalAuthor(owner=case["owner"], model=model, effort=effort).run(case["requirement"])
        write_proposal(res, outp / "proposals" / case["id"], model=model)
        return res

    runs, details = run_benchmark(load_cases(cases), run_case, model_name="gold" if gold else model)
    write_jsonl(outp / "results.jsonl", runs)
    (outp / "details.json").write_text(json.dumps(details, indent=2))
    for d in details:
        click.echo(f"{d['case']:<24} {d['stop']:<14} accuracy={d['accuracy']:.2f}")
    click.echo(f"results: {outp / 'results.jsonl'}  (gate with -p benchmarks/authoring/policy.yaml)")


# --------------------------------------------------------------------------- human labels and holdouts


@main.group()
def label():
    """Human labels that correct an LLM judge."""


@label.command("plan")
@click.argument("results", type=click.Path(exists=True))
@click.option("--eval", "eval_id", required=True)
@click.option("--metric", default=None)
@click.option("--budget", default=100, show_default=True, help="How many items people can label.")
@click.option(
    "--uncertainty-key",
    help="Metadata key holding the judge's uncertainty (0 = sure). Unsure items get picked more often.",
)
@click.option("--seed", default="0", show_default=True, help="Same seed and items, same plan.")
@click.option("-o", "--out", required=True, type=click.Path(dir_okay=False))
def label_plan(results, eval_id, metric, budget, uncertainty_key, seed, out):
    """Choose which items of RESULTS people should label, and write a file to fill in."""
    from .judge import plan_labels
    from .schema import RunSet

    if Path(out).exists():
        _die(f"{out} exists; refusing to overwrite labels")
    try:
        run = RunSet(load_runs(results)).get(eval_id, metric)
        if run is None:
            _die(f"no results for eval '{eval_id}' in {results}")
        items = run.collapse_epochs()
        unc = None
        if uncertainty_key:
            missing = sum(uncertainty_key not in m for _, m in items.values())
            if missing:
                _die(f"{missing} items have no metadata '{uncertainty_key}'")
            unc = [float(m[uncertainty_key]) for _, m in items.values()]
        plan = plan_labels(list(items), budget, uncertainty=unc, seed=seed)
    except (ValueError, FileNotFoundError, ImportError) as e:
        _die(str(e))
    with Path(out).open("w") as fh:
        for sid, p in plan:
            row = {"eval_id": eval_id, "metric": run.metric, "sample_id": sid}
            fh.write(json.dumps({**row, "label_prob": p, "label": None}) + "\n")
    click.echo(f"{len(plan)} of {len(items)} items to label -> {out}")
    click.echo("Fill in every `label`. Don't show labellers the judge's score: it anchors them.")


@main.group()
def holdout():
    """Held-out benchmarks and how worn they are."""


@holdout.command("status")
@click.argument("ledger_path", type=click.Path(exists=True, dir_okay=False))
def holdout_status(ledger_path):
    """Verify a reuse LEDGER and show how much life each benchmark has left."""
    try:
        led = HoldoutLedger(ledger_path)
    except LedgerError as e:
        _die(str(e))
    for b in led.benchmarks:
        name = f"{b.eval_id} (generation {b.generation}, {len(b.items)} items)"
        if b.exhausted:
            click.echo(f"{name}: {b.used}/{b.rounds} rounds used. Exhausted: write new items.")
            continue
        lvl = b.next_level()
        click.echo(
            f"{name}: {b.used}/{b.rounds} rounds used, {b.passes} passed. Next round runs at level "
            f"{lvl:.2g} and needs ~{wear(b.alpha, lvl):.1f}x the items of a first gate."
        )


if __name__ == "__main__":  # pragma: no cover
    main()
