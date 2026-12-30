"""Error budget for a benchmark that is gated against again and again.

Problem
-------
A gate with a 5% false-pass rate has it for *one* decision. Run fifty releases against the
same 500 items, with each new candidate shaped by how the last one did, and "passed the
gate" slowly turns into "learned the gate". Correcting for fifty tests is not enough either:
the usual corrections assume the candidates were not chosen by looking at earlier results.

What a ``holdout:`` rule does
-----------------------------
It implements the accounting of REUSE (Sun et al., 2026, arXiv:2609.33180) for release gates:

* The only thing anyone learns about the holdout is **one bit per round**: certified or not.
  No score, no slice, no p-value. (The full numbers go to a separate audit file.)
* Then the next candidate can depend on the holdout only through the sequence of past
  decisions, and there are countably few of those. Round ``t`` after ``p`` passes is run at

      level(t, p) = alpha / ( T * C(t-1, p) * (p+1)(p+2) )

  for a planned life of ``T`` rounds. Summed over every possible history this is at most
  ``alpha``, so with probability ``1 - alpha`` *no* release in the benchmark's life was
  certified by luck, however cleverly candidates were tuned in between.
* The level shrinks as the benchmark wears out. ``wear`` says how many times more items a
  round needs than the first ever gate would, i.e. when it is time to write new items.

The guarantee needs items that never reach training data and developers who really do see
only the bit. The code enforces what it can: sealed reports, a hash-chained ledger, and item
fingerprints, so renaming a benchmark or dropping a few items does not reset the count.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class LedgerError(ValueError):
    """The ledger is damaged, or was used in a way that voids its guarantee."""


def level(alpha: float, rounds: int, t: int, passes: int) -> float:
    """Error level for round ``t`` (1-based) after ``passes`` earlier passes."""
    if not 1 <= t <= rounds:
        raise ValueError(f"round {t} is outside the planned life of {rounds} rounds")
    if not 0 <= passes <= t - 1:
        raise ValueError("passes must be between 0 and t-1")
    return alpha / (rounds * math.comb(t - 1, passes) * (passes + 1) * (passes + 2))


def wear(alpha: float, lvl: float) -> float:
    """How many times more evidence (about: items) a round needs than a one-off gate."""
    return math.log(1 / lvl) / math.log(1 / alpha)


@dataclass
class Benchmark:
    """One generation of held-out items and what has been spent on it."""

    eval_id: str
    generation: int
    rounds: int
    alpha: float
    items: set[str]
    decisions: list[bool] = field(default_factory=list)
    seen: dict[str, bool] = field(default_factory=dict)  # comparison digest -> decision

    @property
    def used(self) -> int:
        return len(self.decisions)

    @property
    def passes(self) -> int:
        return sum(self.decisions)

    @property
    def exhausted(self) -> bool:
        return self.used >= self.rounds

    def next_level(self) -> float:
        return level(self.alpha, self.rounds, self.used + 1, self.passes)


class HoldoutLedger:
    """Append-only JSONL. Every line carries the hash of the one before it."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.benchmarks: list[Benchmark] = []
        self._head = "0" * 64
        if self.path.exists():
            for n, line in enumerate(self.path.read_text().splitlines(), 1):
                if line.strip():
                    self._replay(n, line)

    # ---- queries ---------------------------------------------------------------
    def find(self, eval_id: str, item_ids: Iterable[str]) -> Benchmark | None:
        """The generation these items belong to: any overlap with old items counts."""
        ids = {item_hash(i) for i in item_ids}
        hits = [b for b in self.benchmarks if b.eval_id == eval_id and b.items & ids]
        return max(hits, key=lambda b: b.used) if hits else None

    # ---- writes ----------------------------------------------------------------
    def open(self, eval_id: str, item_ids: Iterable[str], *, rounds: int, alpha: float) -> Benchmark:
        ids = {item_hash(i) for i in item_ids}
        b = self.find(eval_id, item_ids)
        if b is None:
            gen = 1 + sum(x.eval_id == eval_id for x in self.benchmarks)
            self._append(
                {
                    "type": "open",
                    "eval": eval_id,
                    "generation": gen,
                    "rounds": rounds,
                    "alpha": alpha,
                    "items": sorted(ids),
                }
            )
            return self.benchmarks[-1]
        if (b.rounds, b.alpha) != (rounds, alpha):
            raise LedgerError(
                f"holdout '{eval_id}' was opened with rounds={b.rounds}, alpha={b.alpha}; the policy now says "
                f"rounds={rounds}, alpha={alpha}. The plan is fixed for the life of a benchmark: "
                "restore it, or switch to new items"
            )
        if ids - b.items:
            raise LedgerError(
                f"holdout '{eval_id}' mixes {len(ids & b.items)} used items with {len(ids - b.items)} new ones; "
                "a refresh must replace all items"
            )
        return b

    def record(self, b: Benchmark, digest: str, decision: bool, candidate: str) -> None:
        self._append(
            {
                "type": "round",
                "eval": b.eval_id,
                "generation": b.generation,
                "round": b.used + 1,
                "comparison": digest,
                "candidate": candidate,
                "decision": "pass" if decision else "blocked",
                "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            }
        )

    # ---- internals ---------------------------------------------------------------
    def _append(self, entry: dict[str, Any]) -> None:
        line = json.dumps({**entry, "prev": self._head}, sort_keys=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(line + "\n")
        self._apply(entry)
        self._head = _sha(line)

    def _replay(self, n: int, line: str) -> None:
        try:
            entry = json.loads(line)
            if entry["prev"] != self._head:
                raise LedgerError(
                    f"{self.path}:{n}: hash chain broken (a line was edited, removed or merged)"
                )
            self._apply(entry)
        except (json.JSONDecodeError, KeyError, TypeError, StopIteration) as e:
            raise LedgerError(f"{self.path}:{n}: not a valid ledger entry: {e!r}") from e
        self._head = _sha(line)

    def _apply(self, e: dict[str, Any]) -> None:
        if e["type"] == "open":
            self.benchmarks.append(
                Benchmark(e["eval"], e["generation"], e["rounds"], e["alpha"], set(e["items"]))
            )
            return
        b = next(x for x in self.benchmarks if (x.eval_id, x.generation) == (e["eval"], e["generation"]))
        if e["round"] != b.used + 1:
            raise LedgerError(f"{self.path}: round {e['round']} follows round {b.used} for '{b.eval_id}'")
        b.decisions.append(e["decision"] == "pass")
        b.seen[e["comparison"]] = e["decision"] == "pass"


def item_hash(sample_id: str) -> str:
    return _sha(str(sample_id))[:12]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
