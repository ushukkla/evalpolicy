"""Gate checkpoints *during* training (Hugging Face ``Trainer`` / TRL).

Typical RL post-training picks the checkpoint with the best training reward. When
the reward is a proxy, that's the checkpoint most likely to have learned to game it.
:class:`GateCallback` runs held-out evals on a schedule, gates each checkpoint
against the starting model under a policy, and writes a ledger. Use
:func:`select_checkpoint` to choose the last checkpoint that *passed*, and
``stop_after_failures`` to end a run that keeps failing.

    gate = GateCallback(load_policy("policy.yaml"), eval_fn, out_dir="gate", every_n_steps=50)
    trainer = GRPOTrainer(..., callbacks=[gate])

``eval_fn(model, tokenizer, step) -> list[EvalRun]`` is yours: generation settings,
scorers and datasets stay with the team that owns the eval.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..adapters.jsonl import write_jsonl
from ..engine import Report, Verdict, evaluate
from ..policy import Policy, PolicyError
from ..schema import EvalRun

try:  # transformers is optional: only needed for the callback itself
    from transformers import TrainerCallback
except ImportError:  # pragma: no cover
    TrainerCallback = object  # type: ignore[misc,assignment]

EvalFn = Callable[[Any, Any, int], list[EvalRun]]


class GateCallback(TrainerCallback):  # type: ignore[misc]
    def __init__(
        self,
        policy: Policy,
        eval_fn: EvalFn,
        *,
        out_dir: str | Path,
        every_n_steps: int = 50,
        baseline: list[EvalRun] | None = None,
        stop_after_failures: int | None = None,
        tokenizer: Any = None,
    ):
        held = [r.id for r in policy.rules if r.holdout]
        if held:
            raise PolicyError(
                f"rules {held} hold out their eval, but this callback writes every score to disk and the "
                "training loop reacts to them. Gate held-out evals once, on the checkpoint you want to ship"
            )
        self.policy = policy
        self.eval_fn = eval_fn
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.every = every_n_steps
        self.baseline = baseline
        self.stop_after = stop_after_failures
        self.tokenizer = tokenizer
        self.consecutive_failures = 0
        self.reports: dict[int, Report] = {}
        self._last_logged: dict[str, float] = {}
        self._pending: int | None = None

    # ---- Trainer hooks --------------------------------------------------------
    def on_train_begin(self, args, state, control, model=None, processing_class=None, **kw):
        if self.baseline is None:
            self.baseline = self._run_evals(model, processing_class, state.global_step)
            write_jsonl(self.out / f"step_{state.global_step:06d}.jsonl", self.baseline)
            self._append({"step": state.global_step, "role": "baseline"})
        return control

    # Trainer logs *after* on_step_end, so a due gate waits for that step's log line
    # (so the ledger records fresh training metrics) and runs at the latest on the
    # next step or at train end.
    def on_log(self, args, state, control, logs=None, model=None, processing_class=None, **kw):
        if logs:
            self._last_logged = {k: v for k, v in logs.items() if isinstance(v, (int, float))}
        if self._pending == state.global_step:
            self._gate(state.global_step, model, processing_class, control)
        return control

    def on_step_end(self, args, state, control, model=None, processing_class=None, **kw):
        self._flush(model, processing_class, control)
        if state.global_step > 0 and state.global_step % self.every == 0:
            self._pending = state.global_step
            if not getattr(args, "logging_steps", None) or state.global_step % int(args.logging_steps or 1):
                self._gate(state.global_step, model, processing_class, control)  # no log coming
        return control

    def on_train_end(self, args, state, control, model=None, processing_class=None, **kw):
        self._flush(model, processing_class, control)
        if state.global_step not in self.reports and state.global_step > 0:
            self._gate(state.global_step, model, processing_class, control)
        return control

    def _flush(self, model, processing_class, control) -> None:
        if self._pending is not None:
            self._gate(self._pending, model, processing_class, control)

    # ---- internals ------------------------------------------------------------
    def _run_evals(self, model, processing_class, step: int) -> list[EvalRun]:
        tok = self.tokenizer or processing_class
        was_training = getattr(model, "training", False)
        if hasattr(model, "eval"):
            model.eval()
        try:
            import torch

            with torch.no_grad():
                return self.eval_fn(model, tok, step)
        except ImportError:  # pragma: no cover
            return self.eval_fn(model, tok, step)
        finally:
            if was_training:
                model.train()

    def _gate(self, step: int, model, processing_class, control) -> None:
        self._pending = None
        if step in self.reports:
            return
        runs = self._run_evals(model, processing_class, step)
        write_jsonl(self.out / f"step_{step:06d}.jsonl", runs)
        report = evaluate(self.policy, runs, self.baseline)
        self.reports[step] = report
        (self.out / f"report_{step:06d}.json").write_text(json.dumps(report.to_dict(), indent=2))
        self._append(
            {
                "step": step,
                "role": "checkpoint",
                "verdict": report.verdict.value,
                "train": self._last_logged,
                "checks": {
                    c.name: {
                        "verdict": c.verdict.value,
                        "estimate": c.estimate.mean if c.estimate else None,
                        "lo": c.estimate.lo if c.estimate else None,
                        "hi": c.estimate.hi if c.estimate else None,
                    }
                    for c in report.checks
                },
            }
        )
        if report.verdict == Verdict.FAIL:
            self.consecutive_failures += 1
        else:
            self.consecutive_failures = 0
        if self.stop_after and self.consecutive_failures >= self.stop_after:
            control.should_training_stop = True

    def _append(self, rec: dict) -> None:
        with (self.out / "ledger.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")


def read_ledger(path: str | Path) -> list[dict]:
    p = Path(path)
    if p.is_dir():
        p = p / "ledger.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def select_checkpoint(ledger: list[dict] | str | Path, *, prefer: str = "last") -> int | None:
    """Step of the checkpoint to ship: the last (or first) one whose verdict is pass."""
    rows = read_ledger(ledger) if not isinstance(ledger, list) else ledger
    passing = [r["step"] for r in rows if r.get("role") == "checkpoint" and r.get("verdict") == "pass"]
    if not passing:
        return None
    return passing[-1] if prefer == "last" else passing[0]


def best_by_metric(ledger: list[dict] | str | Path, key: str) -> int | None:
    """What naive selection would ship: the checkpoint with the highest logged ``key``
    (e.g. ``reward``). Useful to contrast with :func:`select_checkpoint`."""
    rows = read_ledger(ledger) if not isinstance(ledger, list) else ledger
    scored = [
        (r["train"][key], r["step"])
        for r in rows
        if r.get("role") == "checkpoint" and key in r.get("train", {})
    ]
    return max(scored)[1] if scored else None
