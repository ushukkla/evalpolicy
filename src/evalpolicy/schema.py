"""Runner-agnostic result schema.

Every adapter (Inspect AI, lm-eval, native JSONL, third-party plugins) normalises
its output into :class:`EvalRun` objects. The policy engine only ever sees this
schema, which is what lets teams own their eval *runners* while the platform owns
the *policy*.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class SampleResult(BaseModel):
    """One scored sample (one epoch of one item)."""

    model_config = ConfigDict(frozen=True)

    sample_id: str
    score: float
    epoch: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    label: float | None = Field(default=None, description="Human score, if a person graded this item.")
    label_prob: float | None = Field(
        default=None, description="Probability with which this item was chosen for human labelling."
    )


class EvalRun(BaseModel):
    """All samples for one (eval, metric, model) triple."""

    eval_id: str
    metric: str
    model: str = "unknown"
    samples: list[SampleResult]
    fingerprint: str | None = Field(
        default=None,
        description="Identity of the eval definition + dataset. Comparisons across "
        "different fingerprints are refused, because the measuring stick changed.",
    )
    source: str = "unknown"
    run_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str]:
        return (self.eval_id, self.metric)

    def collapse_epochs(self) -> dict[str, tuple[float, dict[str, Any]]]:
        """Average repeated epochs per item.

        Treating epochs as independent samples would understate the standard error
        (they are correlated through the item). Averaging per item first is the
        variance-reduction recommended by Miller (2024), "Adding Error Bars to Evals".
        """
        sums: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        meta: dict[str, dict[str, Any]] = {}
        for s in self.samples:
            sums[s.sample_id] += s.score
            counts[s.sample_id] += 1
            meta.setdefault(s.sample_id, s.metadata)
        return {sid: (sums[sid] / counts[sid], meta[sid]) for sid in sums}

    def human_labels(self) -> dict[str, tuple[float, float | None]]:
        """``sample_id -> (label, label_prob)`` for items a person graded."""
        if len({s.sample_id for s in self.samples}) != len(self.samples):
            raise ValueError(
                f"eval '{self.eval_id}' has repeated epochs; judge correction needs one output per item, "
                "because a human label belongs to one specific output"
            )
        return {s.sample_id: (s.label, s.label_prob) for s in self.samples if s.label is not None}


class RunSet:
    """Index of runs by (eval_id, metric)."""

    def __init__(self, runs: list[EvalRun]):
        self._by_key: dict[tuple[str, str], list[EvalRun]] = defaultdict(list)
        for r in runs:
            self._by_key[r.key].append(r)

    def __len__(self) -> int:
        return sum(len(v) for v in self._by_key.values())

    def keys(self) -> list[tuple[str, str]]:
        return sorted(self._by_key)

    def metrics_for(self, eval_id: str) -> list[str]:
        return sorted(m for (e, m) in self._by_key if e == eval_id)

    def get(self, eval_id: str, metric: str | None) -> EvalRun | None:
        """Return the run, merging shards of the same eval if a run was split.

        Raises ValueError if ``metric`` is None and the eval reports several metrics,
        or if shards disagree on fingerprint.
        """
        if metric is None:
            metrics = self.metrics_for(eval_id)
            if not metrics:
                return None
            if len(metrics) > 1:
                raise ValueError(
                    f"eval '{eval_id}' reports several metrics {metrics}; "
                    "the rule must name one with `metric:`"
                )
            metric = metrics[0]
        runs = self._by_key.get((eval_id, metric))
        if not runs:
            return None
        if len(runs) == 1:
            return runs[0]
        fps = {r.fingerprint for r in runs}
        if len(fps) > 1:
            raise ValueError(
                f"runs for {eval_id}/{metric} have conflicting fingerprints {sorted(map(str, fps))}"
            )
        models = {r.model for r in runs}
        return EvalRun(
            eval_id=eval_id,
            metric=metric,
            model=runs[0].model if len(models) == 1 else "+".join(sorted(models)),
            samples=[s for r in runs for s in r.samples],
            fingerprint=runs[0].fingerprint,
            source=runs[0].source,
        )
