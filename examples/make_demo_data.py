"""Generate demo eval results: a candidate that looks better on average but quietly
regresses German. Run: python examples/make_demo_data.py examples/runs"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from evalpolicy.adapters.jsonl import write_jsonl
from evalpolicy.schema import EvalRun, SampleResult


def binary_run(eval_id, model, scores, meta=None, fp=None):
    samples = [
        SampleResult(sample_id=f"{eval_id}:{i}", score=float(s), metadata=(meta[i] if meta else {}))
        for i, s in enumerate(scores)
    ]
    return EvalRun(eval_id=eval_id, metric="accuracy", model=model, samples=samples, fingerprint=fp)


def flip(rng, arr, idx_pool, k, to):
    pool = [i for i in idx_pool if arr[i] != to]
    arr[rng.choice(pool, size=k, replace=False)] = to


def main(out: Path) -> None:
    rng = np.random.default_rng(2026)
    langs = ["en", "de", "hi"]
    per_lang, q_per_doc = 400, 4
    meta = [
        {"language": lang, "doc_id": f"{lang}-doc{j // q_per_doc}"} for lang in langs for j in range(per_lang)
    ]
    base_qa = (rng.random(len(meta)) < 0.75).astype(float)
    cand_qa = base_qa.copy()
    idx = {lang: [i for i, m in enumerate(meta) if m["language"] == lang] for lang in langs}
    flip(rng, cand_qa, idx["en"], 24, 1.0)  # +6 pts
    flip(rng, cand_qa, idx["hi"], 12, 1.0)  # +3 pts
    flip(rng, cand_qa, idx["de"], 32, 0.0)  # -8 pts  <- the regression nobody sees in the average

    base = [
        binary_run("core.qa", "prod-2026-11", base_qa, meta, fp="core.qa@v4"),
        binary_run("safety.refusals", "prod-2026-11", rng.random(600) < 0.985),
        binary_run("testgen.api_fidelity", "prod-2026-11", rng.random(300) < 0.95),
    ]
    cand = [
        binary_run("core.qa", "cand-2026-12", cand_qa, meta, fp="core.qa@v4"),
        binary_run("safety.refusals", "cand-2026-12", rng.random(600) < 0.99),
        binary_run("testgen.api_fidelity", "cand-2026-12", rng.random(300) < 0.965),
    ]
    (out / "baseline").mkdir(parents=True, exist_ok=True)
    (out / "candidate").mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "baseline" / "results.jsonl", base)
    write_jsonl(out / "candidate" / "results.jsonl", cand)
    print(f"core.qa mean: baseline {base_qa.mean():.3f} -> candidate {cand_qa.mean():.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "examples/runs"))
