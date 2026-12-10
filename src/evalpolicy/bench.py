"""Evaluate the eval-authoring agent with evalpolicy itself.

Each benchmark case has a requirement (shown to the agent) and hidden outputs with
labels (never shown). The spec the agent writes is scored on the hidden set. The
benchmark emits ordinary ``EvalRun`` objects, one sample per case, so the agent is
gated like any other model:

* ``author.submitted``: 1 if the agent produced a valid proposal.
* ``author.hidden_accuracy``: fraction of hidden outputs the agent's spec labels correctly (0 if none).
* ``author.hidden_exact``: 1 if it labels every hidden output correctly.
* ``author.tool_calls``: tool calls used (cost; lower is better).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from .author import AuthorResult
from .schema import EvalRun, SampleResult
from .spec import EvalSpec


def load_cases(path: str | Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(Path(path).read_text())
    return data["cases"]


def gold_spec(case: dict[str, Any]) -> EvalSpec:
    return EvalSpec.model_validate(
        {
            "id": f"bench.{case['id']}".replace("-", "_"),
            "owner": case["owner"],
            "description": case["id"],
            **case["gold"],
        }
    )


def hidden_accuracy(spec: EvalSpec, case: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
    wrong = []
    for h in case["hidden"]:
        rec = {k: v for k, v in h.items() if k != "expect"}
        try:
            got = int(spec.score_record(rec))
        except Exception as e:  # a spec that crashes on a record gets it wrong
            got = -1
            h = {**h, "error": str(e)}
        if got != h["expect"]:
            wrong.append({**h, "got": got})
    n = len(case["hidden"])
    return (n - len(wrong)) / n, wrong


def run_benchmark(
    cases: list[dict[str, Any]],
    run_case: Callable[[dict[str, Any]], AuthorResult],
    model_name: str = "author",
) -> tuple[list[EvalRun], list[dict[str, Any]]]:
    per: dict[str, list[SampleResult]] = {
        k: []
        for k in ("author.submitted", "author.hidden_accuracy", "author.hidden_exact", "author.tool_calls")
    }
    details = []
    for case in cases:
        res = run_case(case)
        meta = {"owner": case["owner"]}
        calls = float(sum(1 for e in res.trajectory if "tool" in e))
        if res.proposal is None:
            acc, wrong = 0.0, [{"error": f"no proposal: {res.stop}"}]
        else:
            acc, wrong = hidden_accuracy(res.proposal.spec, case)
        per["author.submitted"].append(
            SampleResult(sample_id=case["id"], score=float(res.proposal is not None), metadata=meta)
        )
        per["author.hidden_accuracy"].append(SampleResult(sample_id=case["id"], score=acc, metadata=meta))
        per["author.hidden_exact"].append(
            SampleResult(sample_id=case["id"], score=float(acc == 1.0), metadata=meta)
        )
        per["author.tool_calls"].append(SampleResult(sample_id=case["id"], score=calls, metadata=meta))
        details.append(
            {
                "case": case["id"],
                "stop": res.stop,
                "turns": res.turns,
                "accuracy": acc,
                "wrong": wrong,
                "usage": res.usage,
            }
        )
    fp = "authoring-bench@" + str(len(cases))
    runs = [
        EvalRun(eval_id=k, metric="score", model=model_name, samples=v, fingerprint=fp, source="bench")
        for k, v in per.items()
    ]
    return runs, details
