"""Declarative eval specs: a team writes *what* to check, never code.

An ``EvalSpec`` is a YAML file with deterministic checks and its own unit tests::

    version: 1
    id: testgen.api_fidelity
    owner: team-testgen
    description: Generated tests only call API methods that exist.
    checks:
      - type: identifiers_in_allowlist
        pattern: "client\\.(\\w+)\\("
        allowlist: [get_user, create_user, delete_user]
    tests:
      - {output: "client.get_user(1)", expect: 1}
      - {output: "client.fetch_user(1)", expect: 0, note: invented method}

Why declarative: specs are reviewable in a diff, safe to run in CI (no arbitrary
code), and an agent can write them while the platform runs them. Every spec must
ship tests that include both a passing and a failing example, so a check that
always returns 1 (or 0) is caught before it guards anything.

``score(spec, records)`` turns model outputs (``{"sample_id", "output", ...}``) into
an ``EvalRun`` that the policy engine can gate.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .schema import EvalRun, SampleResult


class SpecError(Exception):
    pass


class _Check(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: str = Field(default="output", description="Record field the check reads.")


def _compile(pattern: str, flags: str) -> re.Pattern:
    f = 0
    for ch in flags:
        f |= {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL}[ch]
    return re.compile(pattern, f)


class _RegexCheck(_Check):
    pattern: str
    flags: str = Field(default="", pattern=r"^[ims]*$")

    @field_validator("pattern")
    @classmethod
    def _valid(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as e:
            raise ValueError(f"invalid regex {v!r}: {e}") from e
        return v


class RegexPresent(_RegexCheck):
    type: Literal["regex_present"]

    def run(self, rec):
        return bool(_compile(self.pattern, self.flags).search(_get(rec, self.field)))


class RegexAbsent(_RegexCheck):
    type: Literal["regex_absent"]

    def run(self, rec):
        return not _compile(self.pattern, self.flags).search(_get(rec, self.field))


class ContainsAll(_Check):
    type: Literal["contains_all"]
    values: list[str] = Field(min_length=1)
    case_sensitive: bool = False

    def run(self, rec):
        text = _get(rec, self.field)
        t = text if self.case_sensitive else text.lower()
        return all((v if self.case_sensitive else v.lower()) in t for v in self.values)


class ContainsNone(_Check):
    type: Literal["contains_none"]
    values: list[str] = Field(min_length=1)
    case_sensitive: bool = False

    def run(self, rec):
        text = _get(rec, self.field)
        t = text if self.case_sensitive else text.lower()
        return not any((v if self.case_sensitive else v.lower()) in t for v in self.values)


class Length(_Check):
    type: Literal["length"]
    unit: Literal["chars", "words", "lines"] = "chars"
    min: int | None = Field(default=None, ge=0)
    max: int | None = Field(default=None, ge=0)

    def run(self, rec):
        text = _get(rec, self.field)
        n = {"chars": len(text), "words": len(text.split()), "lines": len(text.splitlines())}[self.unit]
        return (self.min is None or n >= self.min) and (self.max is None or n <= self.max)


class JsonValid(_Check):
    type: Literal["json_valid"]
    json_schema: dict[str, Any] | None = Field(default=None, alias="schema")
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    def run(self, rec):
        try:
            obj = json.loads(_get(rec, self.field))
        except (json.JSONDecodeError, TypeError):
            return False
        if self.json_schema is None:
            return True
        try:
            import jsonschema
        except ImportError as e:  # pragma: no cover
            raise SpecError("json_valid with a schema needs `pip install jsonschema`") from e
        return jsonschema.Draft202012Validator(self.json_schema).is_valid(obj)


class IdentifiersInAllowlist(_Check):
    """Every match of ``pattern``'s first group must be in the allowlist.
    The canonical check for "never invent API names"."""

    type: Literal["identifiers_in_allowlist"]
    pattern: str
    allowlist: list[str] = Field(min_length=1)
    require_match: bool = Field(default=False, description="Fail outputs that mention no identifier at all.")

    @field_validator("pattern")
    @classmethod
    def _one_group(cls, v: str) -> str:
        try:
            rx = re.compile(v)
        except re.error as e:
            raise ValueError(f"invalid regex {v!r}: {e}") from e
        if rx.groups < 1:
            raise ValueError("pattern needs a capturing group around the identifier")
        return v

    def run(self, rec):
        found = [m.group(1) for m in re.finditer(self.pattern, _get(rec, self.field))]
        if not found:
            return not self.require_match
        allowed = set(self.allowlist)
        return all(f in allowed for f in found)


class EqualsReference(_Check):
    type: Literal["equals_reference"]
    reference_field: str = "reference"
    normalize: list[Literal["strip", "lower", "collapse_space", "number"]] = Field(
        default_factory=lambda: ["strip"]
    )

    def run(self, rec):
        return _norm(_get(rec, self.field), self.normalize) == _norm(
            _get(rec, self.reference_field), self.normalize
        )


class NumberClose(_Check):
    type: Literal["number_close"]
    reference_field: str = "reference"
    abs_tol: float = Field(default=1e-6, ge=0)
    rel_tol: float = Field(default=0.0, ge=0)
    take: Literal["last", "first", "only"] = "last"

    def run(self, rec):
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", _get(rec, self.field))
        if not nums or (self.take == "only" and len(nums) != 1):
            return False
        raw = nums[-1] if self.take == "last" else nums[0]
        try:
            got = float(raw.replace(",", ""))
            want = float(str(_get(rec, self.reference_field)).replace(",", ""))
        except ValueError:
            return False
        return abs(got - want) <= max(self.abs_tol, self.rel_tol * abs(want))


Check = Annotated[
    RegexPresent
    | RegexAbsent
    | ContainsAll
    | ContainsNone
    | Length
    | JsonValid
    | IdentifiersInAllowlist
    | EqualsReference
    | NumberClose,
    Field(discriminator="type"),
]

CHECK_TYPES = {
    "regex_present": "output must match `pattern` (flags: i, m, s)",
    "regex_absent": "output must NOT match `pattern`",
    "contains_all": "output must contain every string in `values` (case_sensitive: false)",
    "contains_none": "output must contain none of `values`",
    "length": "`unit` chars|words|lines between `min` and `max`",
    "json_valid": "output parses as JSON; optional `schema` (JSON Schema 2020-12)",
    "identifiers_in_allowlist": "every match of `pattern`'s first capture group is in `allowlist`; "
    "`require_match` fails outputs with no identifiers",
    "equals_reference": "output equals record[`reference_field`] after `normalize` "
    "(strip, lower, collapse_space, number)",
    "number_close": "a number in the output (`take` last|first|only) is within `abs_tol`/`rel_tol` "
    "of record[`reference_field`]",
}


class SpecTest(BaseModel):
    model_config = ConfigDict(extra="allow")  # extra fields are record fields (reference, input...)
    output: str
    expect: Literal[0, 1]
    note: str | None = None

    def record(self) -> dict[str, Any]:
        d = self.model_dump()
        d.pop("expect", None)
        d.pop("note", None)
        return d


class EvalSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.\-]*$")
    owner: str
    description: str
    requirement: str | None = Field(default=None, description="The plain-English requirement this encodes.")
    combine: Literal["all", "any"] = "all"
    checks: list[Check] = Field(min_length=1)
    tests: list[SpecTest] = Field(default_factory=list)

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            {"checks": [c.model_dump(by_alias=True) for c in self.checks], "combine": self.combine},
            sort_keys=True,
        )
        return f"{self.id}@{hashlib.sha256(payload.encode()).hexdigest()[:12]}"

    def score_record(self, rec: dict[str, Any]) -> float:
        results = (c.run(rec) for c in self.checks)
        ok = all(results) if self.combine == "all" else any(results)
        return 1.0 if ok else 0.0


def _get(rec: dict[str, Any], field: str) -> str:
    if field not in rec:
        raise SpecError(f"record has no field '{field}'")
    v = rec[field]
    return v if isinstance(v, str) else json.dumps(v) if isinstance(v, (dict, list)) else str(v)


def _norm(s: str, steps) -> str:
    for st in steps:
        if st == "strip":
            s = s.strip()
        elif st == "lower":
            s = s.lower()
        elif st == "collapse_space":
            s = " ".join(s.split())
        elif st == "number":
            try:
                f = float(s.replace(",", "").strip())
                s = str(int(f)) if f == int(f) else str(f)
            except ValueError:
                pass
    return s


# --------------------------------------------------------------------------- loading / testing


def parse_spec(text: str) -> EvalSpec:
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise SpecError(f"invalid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise SpecError("spec must be a mapping")
    try:
        return EvalSpec.model_validate(raw)
    except ValidationError as e:
        raise SpecError(str(e)) from e


def load_spec(path: str | Path) -> EvalSpec:
    return parse_spec(Path(path).read_text())


class SpecTestReport(BaseModel):
    passed: int
    failed: list[dict[str, Any]]
    n_pos: int
    n_neg: int
    problems: list[str]

    @property
    def ok(self) -> bool:
        return not self.failed and not self.problems


def run_spec_tests(spec: EvalSpec, min_each: int = 2) -> SpecTestReport:
    failed, passed = [], 0
    for i, t in enumerate(spec.tests):
        try:
            got = spec.score_record(t.record())
        except SpecError as e:
            failed.append({"test": i, "output": t.output[:200], "error": str(e)})
            continue
        if int(got) == t.expect:
            passed += 1
        else:
            failed.append(
                {"test": i, "output": t.output[:200], "expected": t.expect, "got": int(got), "note": t.note}
            )
    n_pos = sum(t.expect == 1 for t in spec.tests)
    n_neg = sum(t.expect == 0 for t in spec.tests)
    problems = []
    if n_pos < min_each or n_neg < min_each:
        problems.append(
            f"need at least {min_each} passing and {min_each} failing test examples "
            f"(have {n_pos} passing, {n_neg} failing): a check is only trustworthy if it is shown to reject"
        )
    return SpecTestReport(passed=passed, failed=failed, n_pos=n_pos, n_neg=n_neg, problems=problems)


# --------------------------------------------------------------------------- scoring


def read_records(path: str | Path) -> list[dict[str, Any]]:
    recs = []
    for lineno, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if "sample_id" not in r:
            raise SpecError(f"{path}:{lineno}: record needs a sample_id")
        recs.append(r)
    return recs


def score(
    spec: EvalSpec,
    records: list[dict[str, Any]],
    model: str = "unknown",
    metadata_keys: list[str] | None = None,
) -> EvalRun:
    """Score records into an EvalRun. Record fields other than the text fields are
    kept as metadata (for ``slice_by`` / ``cluster_by``) unless ``metadata_keys`` limits them."""
    samples = []
    for r in records:
        meta = r.get("metadata") or {}
        if metadata_keys is not None:
            meta = {k: meta[k] for k in metadata_keys if k in meta}
        samples.append(
            SampleResult(
                sample_id=str(r["sample_id"]),
                score=spec.score_record(r),
                epoch=int(r.get("epoch", 0)),
                metadata=meta,
            )
        )
    run_model = records[0].get("model", model) if records else model
    return EvalRun(
        eval_id=spec.id,
        metric="pass",
        model=run_model,
        samples=samples,
        fingerprint=spec.fingerprint,
        source="spec",
    )
