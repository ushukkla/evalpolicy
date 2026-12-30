"""Human label files: one JSON object per item sent to a human.

``{"eval_id", "metric"?, "sample_id", "label_prob", "label"}``

``evalpolicy label plan`` writes the file with ``label: null``; people fill it in; ``evalpolicy
gate --labels`` joins it to the results. The plan deliberately leaves out the judge's score:
showing it anchors the labeller to the very number they are supposed to check.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .schema import EvalRun


def read_labels(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{n}: invalid JSON: {e}") from e
        if not isinstance(row, dict) or not {"eval_id", "sample_id", "label"} <= row.keys():
            raise ValueError(f"{path}:{n}: needs eval_id, sample_id and label")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no labels")
    return rows


def attach_labels(runs: list[EvalRun], rows: list[dict[str, Any]]) -> list[EvalRun]:
    """Join labels onto runs. Anything that would bias the sample is an error."""
    blank = [r["sample_id"] for r in rows if r["label"] is None]
    if blank:
        raise ValueError(
            f"{len(blank)} planned items have no label yet (e.g. {blank[:3]}). Label all of them: people skip "
            "the hard ones, and a sample without the hard ones overstates quality"
        )
    by_eval: dict[tuple[str, str | None], dict[str, dict]] = defaultdict(dict)
    for r in rows:
        bucket = by_eval[(r["eval_id"], r.get("metric"))]
        if str(r["sample_id"]) in bucket:
            raise ValueError(f"item '{r['sample_id']}' of '{r['eval_id']}' is labelled twice")
        bucket[str(r["sample_id"])] = r

    out, used = [], set()
    for run in runs:
        key = next((k for k in ((run.eval_id, run.metric), (run.eval_id, None)) if k in by_eval), None)
        if key is None:
            out.append(run)
            continue
        labs, probs = by_eval[key], {}
        weighted = [r.get("label_prob") is not None for r in labs.values()]
        if any(weighted) and not all(weighted):
            raise ValueError(f"'{run.eval_id}': label_prob is set on some labels but not all")
        samples = []
        for s in run.samples:
            r = labs.get(s.sample_id)
            if r is None:
                samples.append(s)
                continue
            used.add((key, s.sample_id))
            probs[s.sample_id] = r.get("label_prob")
            samples.append(
                s.model_copy(update={"label": float(r["label"]), "label_prob": r.get("label_prob")})
            )
        out.append(run.model_copy(update={"samples": samples}))
    missing = [sid for k, labs in by_eval.items() for sid in labs if (k, sid) not in used]
    if missing:
        raise ValueError(f"{len(missing)} labels match no result (e.g. {missing[:3]}); wrong file or model?")
    return out
