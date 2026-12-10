from __future__ import annotations

import numpy as np
import pytest

from evalpolicy.schema import EvalRun, SampleResult


def make_run(eval_id, scores, metric="acc", model="m", meta=None, fingerprint=None, ids=None, epochs=1):
    samples = []
    for i, s in enumerate(scores):
        sid = ids[i] if ids is not None else f"q{i}"
        m = meta[i] if meta is not None else {}
        for e in range(epochs):
            samples.append(SampleResult(sample_id=sid, score=float(s), epoch=e, metadata=m))
    return EvalRun(eval_id=eval_id, metric=metric, model=model, samples=samples, fingerprint=fingerprint)


def bernoulli(p, n, seed=0):
    return (np.random.default_rng(seed).random(n) < p).astype(float)


@pytest.fixture
def write(tmp_path):
    def _write(name, text):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return p

    return _write
