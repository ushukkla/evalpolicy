"""lm-evaluation-harness sample logs (``samples_<task>_<timestamp>.jsonl``).

Produced by ``lm_eval ... --log_samples --output_path out/``. Metric names follow
lm-eval's ``metric,filter`` convention (e.g. ``exact_match,strict-match``); the
``none`` filter is dropped so plain ``acc`` works. The fingerprint hashes the
documents' ``doc_hash`` values, so a changed dataset is detected.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from numbers import Number
from pathlib import Path

from ..schema import EvalRun, SampleResult

_NAME = re.compile(r"^samples_(?P<task>.+)_(?P<ts>\d{4}-\d{2}-\d{2}T[\d\-\.:]+)\.jsonl$")


class LmEvalAdapter:
    name = "lm_eval"

    def detect(self, path: Path) -> bool:
        return path.name.startswith("samples_") and path.suffix == ".jsonl"

    def load(self, path: Path) -> list[EvalRun]:
        m = _NAME.match(path.name)
        task = m.group("task") if m else path.stem.removeprefix("samples_")
        model = _model_name(path)

        per_metric: dict[str, list[SampleResult]] = defaultdict(list)
        hashes: set[str] = set()
        with path.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                flt = rec.get("filter", "none")
                if "doc_hash" in rec:
                    hashes.add(rec["doc_hash"])
                for metric in rec.get("metrics", []):
                    val = rec.get(metric)
                    if isinstance(val, bool) or isinstance(val, Number):
                        name = metric if flt == "none" else f"{metric},{flt}"
                        per_metric[name].append(SampleResult(sample_id=str(rec["doc_id"]), score=float(val)))
        fp = None
        if hashes:
            digest = hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()[:12]
            fp = f"{task}|docs:{digest}"
        return [
            EvalRun(
                eval_id=task, metric=metric, model=model, samples=s, fingerprint=fp, source=f"lm_eval:{path}"
            )
            for metric, s in per_metric.items()
        ]


def _model_name(path: Path) -> str:
    for res in sorted(path.parent.glob("results_*.json"), reverse=True):
        try:
            data = json.loads(res.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        name = data.get("model_name") or (data.get("config") or {}).get("model_args")
        if name:
            return str(name)
    return path.parent.name or "unknown"
