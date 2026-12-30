"""Policy-as-code: the YAML contract between a platform team and product teams.

Governance model
----------------
* The **platform** writes an org policy with *locked* rules: the floors.
* A **team** writes a policy that ``extends`` it. The team can add rules, and it can
  override a locked rule only by making it *stricter*. Loosening a floor is a load
  error, not a review comment. Unlocked parent rules are defaults the team may
  change.
* **Waivers** are explicit, owned, and expire. A rule marked ``waivable: false`` can
  never be waived. Expired waivers are ignored, so a forgotten waiver fails closed.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class PolicyError(Exception):
    """Raised for invalid policies, including attempts to loosen a locked rule."""


class JudgeSpec(BaseModel):
    """The scores come from an LLM judge: correct them with human labels (see ``judge.py``)."""

    model_config = ConfigDict(extra="forbid")

    min_labels: int = Field(default=100, ge=50, description="Human labels needed per model.")
    min_slice_labels: int = Field(default=30, ge=20, description="Human labels needed in each slice.")


class HoldoutSpec(BaseModel):
    """The eval is a reused, secret benchmark: report one bit per round (see ``reuse.py``)."""

    model_config = ConfigDict(extra="forbid")

    rounds: int = Field(default=50, ge=1, le=10_000, description="Gate runs planned before new items.")


class _Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    eval: str
    metric: str | None = None
    description: str | None = None
    locked: bool = False
    waivable: bool = True
    min_samples: int = Field(default=30, ge=1)
    slice_by: str | None = Field(
        default=None,
        description="Metadata key. The rule is also checked inside every slice, so a "
        "regression hidden by the aggregate (e.g. one language) still fails.",
    )
    min_slice_samples: int = Field(default=30, ge=1)
    cluster_by: str | None = Field(
        default=None, description="Metadata key for cluster-robust standard errors."
    )
    method: Literal["auto", "wilson", "t", "bootstrap", "anytime"] = Field(
        default="auto",
        description="`anytime` stays valid if you look at partial results or add items later.",
    )
    bounds: tuple[float, float] = Field(
        default=(0.0, 1.0), description="Score range. Only `anytime` and `holdout` rules use it."
    )
    judge: JudgeSpec | None = None
    holdout: HoldoutSpec | None = None

    @model_validator(mode="after")
    def _compatible(self):
        if not self.bounds[0] < self.bounds[1]:
            raise ValueError(f"rule '{self.id}': bounds must be [low, high] with low < high")
        if self.holdout and self.method not in ("auto", "anytime"):
            raise ValueError(
                f"rule '{self.id}': a holdout runs at very small error levels where only the finite-sample "
                "`anytime` test is trustworthy; drop `method`"
            )
        if self.judge and (self.holdout or self.method not in ("auto", "t")):
            raise ValueError(
                f"rule '{self.id}': `judge` works with the default method only, not with "
                "`anytime`, `wilson`, `bootstrap` or `holdout`"
            )
        return self

    @property
    def anytime(self) -> bool:
        return self.method == "anytime" and self.holdout is None


class ThresholdRule(_Rule):
    type: Literal["threshold"] = "threshold"
    op: Literal[">=", "<="] = ">="
    value: float


class NonRegressionRule(_Rule):
    """Candidate must not be worse than baseline by more than ``margin``
    (a non-inferiority test on paired per-item differences)."""

    type: Literal["non_regression"] = "non_regression"
    margin: float = Field(ge=0.0)
    higher_is_better: bool = True
    min_overlap: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Minimum share of candidate items that must also appear in the baseline.",
    )


Rule = Annotated[ThresholdRule | NonRegressionRule, Field(discriminator="type")]


class Waiver(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule: str
    reason: str = Field(min_length=1)
    approved_by: str = Field(min_length=1)
    expires: dt.date
    ticket: str | None = None


class EvalOwner(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    owner: str
    description: str | None = None


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alpha: float = Field(default=0.05, gt=0.0, lt=0.5)
    on_inconclusive: Literal["block", "warn"] = "block"
    max_waiver_days: int = Field(default=90, ge=1)


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    name: str
    extends: str | None = None
    settings: Settings = Field(default_factory=Settings)
    evals: list[EvalOwner] = Field(default_factory=list)
    rules: list[Rule] = Field(default_factory=list)
    waivers: list[Waiver] = Field(default_factory=list)
    lineage: list[str] = Field(default_factory=list, description="Filled by the loader.")

    @model_validator(mode="after")
    def _unique_ids(self) -> Policy:
        ids = [r.id for r in self.rules]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate rule ids: {sorted(dupes)}")
        held = {r.eval for r in self.rules if r.holdout}
        leaks = sorted(r.id for r in self.rules if r.eval in held and not r.holdout)
        if leaks:
            raise ValueError(
                f"rules {leaks} would publish scores of an eval that another rule holds out; "
                "make them `holdout` rules too, or point them at a different eval"
            )
        return self

    def rule(self, rule_id: str) -> ThresholdRule | NonRegressionRule:
        for r in self.rules:
            if r.id == rule_id:
                return r
        raise KeyError(rule_id)

    def owner_of(self, eval_id: str) -> str | None:
        for e in self.evals:
            if e.id == eval_id:
                return e.owner
        return None


# --------------------------------------------------------------------------- loading


def load_policy(path: str | Path) -> Policy:
    """Load a policy, resolving ``extends`` chains and enforcing tightening-only."""
    return _load(Path(path).resolve(), seen=())


def _load(path: Path, seen: tuple[Path, ...]) -> Policy:
    if path in seen:
        chain = " -> ".join(str(p) for p in (*seen, path))
        raise PolicyError(f"circular extends: {chain}")
    try:
        raw = yaml.safe_load(path.read_text())
    except FileNotFoundError as e:
        raise PolicyError(f"policy file not found: {path}") from e
    except yaml.YAMLError as e:
        raise PolicyError(f"{path}: invalid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise PolicyError(f"{path}: policy must be a mapping")
    try:
        child = Policy.model_validate(raw)
    except ValidationError as e:
        raise PolicyError(f"{path}: {e}") from e
    if child.extends is None:
        child.lineage = [child.name]
        return child
    parent = _load((path.parent / child.extends).resolve(), seen=(*seen, path))
    return merge(parent, child, raw_child=raw)


def merge(parent: Policy, child: Policy, raw_child: dict[str, Any] | None = None) -> Policy:
    """Merge ``child`` onto ``parent``. Raises PolicyError on any loosening."""
    where = f"policy '{child.name}' (extends '{parent.name}')"
    errors: list[str] = []

    # Settings: unspecified child settings inherit; specified ones may only tighten.
    raw_settings = (raw_child or {}).get("settings", {}) or {}
    ps, cs = parent.settings, child.settings
    settings = Settings(
        alpha=cs.alpha if "alpha" in raw_settings else ps.alpha,
        on_inconclusive=cs.on_inconclusive if "on_inconclusive" in raw_settings else ps.on_inconclusive,
        max_waiver_days=cs.max_waiver_days if "max_waiver_days" in raw_settings else ps.max_waiver_days,
    )
    if settings.alpha > ps.alpha:
        errors.append(f"settings.alpha {settings.alpha} is looser than parent {ps.alpha}")
    if ps.on_inconclusive == "block" and settings.on_inconclusive == "warn":
        errors.append("settings.on_inconclusive cannot relax 'block' to 'warn'")
    if settings.max_waiver_days > ps.max_waiver_days:
        errors.append(
            f"settings.max_waiver_days {settings.max_waiver_days} exceeds parent {ps.max_waiver_days}"
        )

    rules = {r.id: r for r in parent.rules}
    for cr in child.rules:
        pr = rules.get(cr.id)
        if pr is not None and type(pr) is type(cr):
            # An override only changes the fields it spells out; the rest inherit.
            data = pr.model_dump()
            data.update(cr.model_dump(include=cr.model_fields_set))
            try:
                cr = type(pr).model_validate(data)
            except ValidationError as e:
                raise PolicyError(f"{where}: {e}") from e
        if pr is not None and pr.locked:
            errors.extend(f"rule '{cr.id}': {msg}" for msg in _loosenings(pr, cr))
            cr = cr.model_copy(update={"locked": True})
        rules[cr.id] = cr

    owners = {e.id: e for e in parent.evals}
    for e in child.evals:
        if e.id in owners and owners[e.id].owner != e.owner:
            errors.append(
                f"eval '{e.id}' is owned by '{owners[e.id].owner}' in the parent; '{e.owner}' cannot claim it"
            )
        owners.setdefault(e.id, e)

    if errors:
        raise PolicyError(f"{where} loosens locked policy:\n  - " + "\n  - ".join(errors))

    try:
        return Policy(
            name=child.name,
            extends=child.extends,
            settings=settings,
            evals=list(owners.values()),
            rules=list(rules.values()),
            waivers=[*parent.waivers, *child.waivers],
            lineage=[*parent.lineage, child.name],
        )
    except ValidationError as e:
        raise PolicyError(f"{where}: {e}") from e


def _loosenings(p: Any, c: Any) -> list[str]:
    out: list[str] = []
    if type(p) is not type(c):
        return [f"type changed from {p.type} to {c.type}"]
    if (p.eval, p.metric) != (c.eval, c.metric):
        out.append(f"target changed from {p.eval}/{p.metric} to {c.eval}/{c.metric}")
    if p.waivable is False and c.waivable is True:
        out.append("cannot make a non-waivable rule waivable")
    if c.min_samples < p.min_samples:
        out.append(f"min_samples lowered {p.min_samples} -> {c.min_samples}")
    if p.slice_by is not None and c.slice_by != p.slice_by:
        out.append(f"slice_by '{p.slice_by}' cannot be removed or changed")
    if p.slice_by is not None and c.min_slice_samples > p.min_slice_samples:
        out.append("min_slice_samples raised (fewer slices would be checked)")
    if p.cluster_by is not None and c.cluster_by != p.cluster_by:
        out.append(f"cluster_by '{p.cluster_by}' cannot be removed or changed")
    if p.method == "anytime" and c.method != "anytime":
        out.append(f"method changed anytime -> {c.method} (peeking would no longer be safe)")
    if c.bounds != p.bounds:
        out.append(f"bounds changed {p.bounds} -> {c.bounds}")
    if p.holdout is not None and c.holdout != p.holdout:
        out.append("holdout cannot be removed or changed")
    if p.judge is not None:
        if c.judge is None:
            out.append("judge correction cannot be removed")
        elif c.judge.min_labels < p.judge.min_labels or c.judge.min_slice_labels < p.judge.min_slice_labels:
            out.append("judge label requirements lowered")
    if isinstance(p, ThresholdRule):
        if c.op != p.op:
            out.append(f"op changed {p.op} -> {c.op}")
        elif (p.op == ">=" and c.value < p.value) or (p.op == "<=" and c.value > p.value):
            out.append(f"threshold loosened {p.op} {p.value} -> {c.op} {c.value}")
    if isinstance(p, NonRegressionRule):
        if c.margin > p.margin:
            out.append(f"margin widened {p.margin} -> {c.margin}")
        if c.higher_is_better != p.higher_is_better:
            out.append("higher_is_better changed")
        if c.min_overlap < p.min_overlap:
            out.append(f"min_overlap lowered {p.min_overlap} -> {c.min_overlap}")
    return out


def validate_waivers(policy: Policy, today: dt.date) -> list[str]:
    """Static problems with waivers (unknown rules, non-waivable, too long)."""
    problems = []
    ids = {r.id for r in policy.rules}
    for w in policy.waivers:
        if w.rule not in ids:
            problems.append(f"waiver for unknown rule '{w.rule}'")
            continue
        if not policy.rule(w.rule).waivable:
            problems.append(f"rule '{w.rule}' is not waivable (waiver by {w.approved_by} rejected)")
        if (w.expires - today).days > policy.settings.max_waiver_days:
            problems.append(
                f"waiver for '{w.rule}' expires {w.expires}, beyond max_waiver_days="
                f"{policy.settings.max_waiver_days}"
            )
    return problems
