"""Native format: one JSON object per scored sample.

This is the "bring your own runner" path. Any team can emit it from any stack::

    {"eval_id": "testgen.api_fidelity", "metric": "accuracy", "model": "m1",
     "sample_id": "q17", "score": 1, "epoch": 0, "metadata": {"lang": "de"},
     "fingerprint": "api-fidelity@v3"}

``epoch``, ``metadata``, ``model`` and ``fingerprint`` are optional. When ``score`` comes from
an LLM judge, items a person also graded may carry ``label`` and ``label_prob``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ..schema import EvalRun, SampleResult

REQUIRED = ("eval_id", "metric", "sample_id", "score")


class JsonlAdapter:
    name = "jsonl"

    def detect(self, path: Path) -> bool:
        if path.suffix != ".jsonl" or path.name.startswith("samples_"):
            return False
        with path.open() as fh:
            for line in fh:
                if line.strip():
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        return False
                    return isinstance(obj, dict) and all(k in obj for k in REQUIRED)
        return False

    def load(self, path: Path) -> list[EvalRun]:
        groups: dict[tuple, list[SampleResult]] = defaultdict(list)
        fps: dict[tuple, set] = defaultdict(set)
        with path.open() as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                missing = [k for k in REQUIRED if k not in obj]
                if missing:
                    raise ValueError(f"{path}:{lineno}: missing {missing}")
                key = (obj["eval_id"], obj["metric"], obj.get("model", "unknown"))
                groups[key].append(
                    SampleResult(
                        sample_id=str(obj["sample_id"]),
                        score=float(obj["score"]),
                        epoch=int(obj.get("epoch", 0)),
                        metadata=obj.get("metadata") or {},
                        label=obj.get("label"),
                        label_prob=obj.get("label_prob"),
                    )
                )
                fps[key].add(obj.get("fingerprint"))
        runs = []
        for (eval_id, metric, model), samples in groups.items():
            fp = fps[(eval_id, metric, model)]
            if len(fp) > 1:
                raise ValueError(f"{path}: mixed fingerprints for {eval_id}/{metric}: {fp}")
            runs.append(
                EvalRun(
                    eval_id=eval_id,
                    metric=metric,
                    model=model,
                    samples=samples,
                    fingerprint=next(iter(fp)),
                    source=f"jsonl:{path}",
                )
            )
        return runs


def write_jsonl(path: str | Path, runs: list[EvalRun]) -> None:
    """Serialise runs in the native format (handy for custom runners and tests)."""
    with Path(path).open("w") as fh:
        for r in runs:
            for s in r.samples:
                rec = {
                    "eval_id": r.eval_id,
                    "metric": r.metric,
                    "model": r.model,
                    "sample_id": s.sample_id,
                    "score": s.score,
                    "epoch": s.epoch,
                }
                if s.metadata:
                    rec["metadata"] = s.metadata
                if s.label is not None:
                    rec["label"] = s.label
                    if s.label_prob is not None:
                        rec["label_prob"] = s.label_prob
                if r.fingerprint:
                    rec["fingerprint"] = r.fingerprint
                fh.write(json.dumps(rec) + "\n")
