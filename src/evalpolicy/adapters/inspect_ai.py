"""Inspect AI logs (``.eval`` or ``.json``). Requires ``pip install evalpolicy[inspect]``.

Each scorer becomes one metric. Dict-valued scores become ``scorer.key`` metrics.
Letter grades (C/I/P/N) map through Inspect's own ``value_to_float``.
Samples that errored carry no score and are dropped (counted in run metadata).
"""

from __future__ import annotations

from collections import defaultdict
from numbers import Number
from pathlib import Path

from ..schema import EvalRun, SampleResult


class InspectAdapter:
    name = "inspect"

    def detect(self, path: Path) -> bool:
        if path.suffix == ".eval":
            return True
        if path.suffix != ".json" or path.name.startswith("results_"):
            return False
        try:
            head = path.open().read(4096)
        except (OSError, UnicodeDecodeError):
            return False
        return '"eval"' in head and '"version"' in head and '"status"' in head

    def load(self, path: Path) -> list[EvalRun]:
        try:
            from inspect_ai.log import read_eval_log
            from inspect_ai.scorer import value_to_float
        except ImportError as e:  # pragma: no cover - exercised only without the extra
            raise ImportError("reading Inspect logs needs `pip install evalpolicy[inspect]`") from e

        log = read_eval_log(str(path))
        spec = log.eval
        to_float = value_to_float()
        ds = spec.dataset
        fingerprint = f"{spec.task}@{spec.task_version}|{ds.name or ds.location or '?'}"

        per_metric: dict[str, list[SampleResult]] = defaultdict(list)
        errored = 0
        for s in log.samples or []:
            if s.error is not None or not s.scores:
                errored += 1
                continue
            meta = {k: v for k, v in (s.metadata or {}).items() if _scalar(v)}
            for scorer, score in s.scores.items():
                for metric, val in _flatten(scorer, score.value, to_float):
                    per_metric[metric].append(
                        SampleResult(sample_id=str(s.id), score=val, epoch=s.epoch, metadata=meta)
                    )
        if not per_metric:
            raise ValueError(
                f"{path}: Inspect run '{spec.task}' ended with status '{log.status}' and has "
                f"no scored samples ({errored} errored)"
            )
        return [
            EvalRun(
                eval_id=spec.task,
                metric=metric,
                model=spec.model,
                samples=samples,
                fingerprint=fingerprint,
                source=f"inspect:{path}",
                run_id=spec.run_id,
                metadata={"errored_samples": errored, "status": log.status},
            )
            for metric, samples in per_metric.items()
        ]


def _scalar(v) -> bool:
    return isinstance(v, (str, int, float, bool)) or v is None


def _flatten(scorer: str, value, to_float):
    if isinstance(value, bool):
        yield scorer, float(value)
    elif isinstance(value, Number):
        yield scorer, float(value)
    elif isinstance(value, str):
        yield scorer, float(to_float(value))
    elif isinstance(value, dict):
        for k, v in value.items():
            if isinstance(v, (bool, Number)):
                yield f"{scorer}.{k}", float(v)
            elif isinstance(v, str):
                yield f"{scorer}.{k}", float(to_float(v))
    # lists and other shapes carry no single per-sample score; skip them.


__all__ = ["InspectAdapter"]
