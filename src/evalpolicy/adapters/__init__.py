"""Adapters turn any runner's output into :class:`~evalpolicy.schema.EvalRun`.

Built-ins: native JSONL, Inspect AI logs, lm-evaluation-harness sample logs.
Third parties register more under the ``evalpolicy.adapters`` entry-point group;
each entry point must resolve to an object with ``name``, ``detect(path)`` and
``load(path)``.
"""

from __future__ import annotations

from importlib.metadata import entry_points
from pathlib import Path
from typing import Protocol, runtime_checkable

from ..schema import EvalRun


@runtime_checkable
class Adapter(Protocol):
    name: str

    def detect(self, path: Path) -> bool: ...

    def load(self, path: Path) -> list[EvalRun]: ...


def registry() -> list[Adapter]:
    from .inspect_ai import InspectAdapter
    from .jsonl import JsonlAdapter
    from .lm_eval import LmEvalAdapter

    adapters: list[Adapter] = [JsonlAdapter(), InspectAdapter(), LmEvalAdapter()]
    for ep in entry_points(group="evalpolicy.adapters"):
        obj = ep.load()
        adapters.append(obj() if isinstance(obj, type) else obj)
    return adapters


def load_runs(*paths: str | Path, adapter: str | None = None) -> list[EvalRun]:
    """Load every run under the given files/directories.

    Files no adapter recognises are skipped; a path that yields nothing at all is an
    error, so a typo in CI cannot silently produce an empty (and failing) gate.
    """
    adapters = registry()
    if adapter is not None:
        adapters = [a for a in adapters if a.name == adapter]
        if not adapters:
            raise ValueError(f"unknown adapter '{adapter}'")
    runs: list[EvalRun] = []
    for p in map(Path, paths):
        if not p.exists():
            raise FileNotFoundError(p)
        files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
        found = 0
        for f in files:
            for a in adapters:
                if a.detect(f):
                    loaded = a.load(f)
                    runs.extend(loaded)
                    found += len(loaded)
                    break
        if found == 0:
            raise ValueError(f"no eval results recognised under {p}")
    return runs


__all__ = ["Adapter", "load_runs", "registry"]
