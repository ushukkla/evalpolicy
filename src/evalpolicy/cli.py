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
from .policy import PolicyError, load_policy, validate_waivers
from .report import to_markdown, to_text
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
def gate(policy_path, candidate, baseline, adapter, json_out, md_out, today):
    """Decide whether the candidate may ship under POLICY."""
    try:
        policy = load_policy(policy_path)
        cand = load_runs(*candidate, adapter=adapter)
        base = load_runs(*baseline, adapter=adapter) if baseline else None
    except (PolicyError, ValueError, FileNotFoundError, ImportError) as e:
        _die(str(e))
    report = evaluate(policy, cand, base, today=today.date() if today else None)
    click.echo(to_text(report))
    if json_out:
        Path(json_out).write_text(json.dumps(report.to_dict(), indent=2))
    if md_out:
        Path(md_out).write_text(to_markdown(report))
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


if __name__ == "__main__":  # pragma: no cover
    main()
