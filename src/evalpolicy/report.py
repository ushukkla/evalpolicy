"""Human-readable renderings of a gate report (Markdown for PR comments, plain text for logs)."""

from __future__ import annotations

from .engine import Check, Report, Verdict

_ICON = {
    Verdict.PASS: "✅",
    Verdict.FAIL: "❌",
    Verdict.INCONCLUSIVE: "⚠️",
    Verdict.WAIVED: "🟦",
    Verdict.SKIPPED: "⏭️",
    Verdict.ERROR: "💥",
}


def _fmt(x: float | None, pct: bool = False) -> str:
    if x is None:
        return "—"
    if pct:
        return f"{x:+.3f}"
    return f"{x:.3f}"


def _interval(c: Check) -> str:
    if c.sealed:
        return "sealed"
    e = c.estimate
    if e is None:
        return "—"
    signed = c.kind == "non_regression"
    return f"{_fmt(e.mean, signed)} [{_fmt(e.lo, signed)}, {_fmt(e.hi, signed)}]"


def _p(x: float | None) -> str:
    if x is None:
        return "—"
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def to_markdown(report: Report) -> str:
    level = round((1 - 2 * report.alpha) * 100)
    head = {
        Verdict.PASS: "✅ **PASS**: every requirement holds at the stated confidence.",
        Verdict.FAIL: "❌ **FAIL**: at least one blocking requirement is violated.",
        Verdict.INCONCLUSIVE: "⚠️ **INCONCLUSIVE**: not enough evidence either way; see *items needed*.",
    }[report.verdict]
    lines = [
        f"## evalpolicy gate: `{report.policy}`",
        "",
        head,
        "",
        f"Policy chain: {' → '.join(f'`{p}`' for p in report.lineage)} · α = {report.alpha} "
        f"(intervals are {level}% so a bound is the one-sided test) · inconclusive → **{report.on_inconclusive}**",
        f"Candidate: {', '.join(report.candidate_models) or '—'}"
        + (f" · Baseline: {', '.join(report.baseline_models)}" if report.baseline_models else ""),
        "",
        "| | Check | Requirement | Estimate [interval] | n | p(pass) | p(fail, Holm) | Note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in report.checks:
        n = str(c.estimate.n) if c.estimate and not c.sealed else "—"
        p_pass, p_fail = (None, None) if c.sealed else (c.p_pass, c.p_fail_adj)
        note = c.reason
        if c.n_needed:
            note += f"; ≈{c.n_needed} items needed"
        if c.kind == "non_regression" and c.baseline_mean is not None and not c.sealed:
            note += f"; cand {c.candidate_mean:.3f} vs base {c.baseline_mean:.3f}"
        if c.notes:
            note += "; " + "; ".join(c.notes)
        if c.owner:
            note += f"; owner `{c.owner}`"
        block = "" if c.blocking or c.verdict in (Verdict.PASS,) else " (non-blocking)"
        lines.append(
            f"| {_ICON[c.verdict]} | `{c.name}` | {c.requirement or '—'} | {_interval(c)} | {n} "
            f"| {_p(p_pass)} | {_p(p_fail)} | {note}{block} |"
        )
    if report.policy_warnings:
        lines += ["", "**Policy warnings**", ""] + [f"- {w}" for w in report.policy_warnings]
    return "\n".join(lines) + "\n"


def to_text(report: Report) -> str:
    stage = " (interim look)" if report.interim else ""
    out = [f"evalpolicy gate [{report.policy}]{stage} -> {report.verdict.value.upper()}"]
    width = max((len(c.name) for c in report.checks), default=10)
    for c in report.checks:
        extra = f" (~{c.n_needed} items needed)" if c.n_needed else ""
        out.append(f"  {c.verdict.value.upper():<12} {c.name:<{width}}  {_interval(c):<28} {c.reason}{extra}")
        out += [f"  {'':<12} {'':<{width}}  · {n}" for n in c.notes]
    for w in report.policy_warnings:
        out.append(f"  WARNING      {w}")
    return "\n".join(out)
