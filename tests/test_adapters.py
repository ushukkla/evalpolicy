import json
import sys

import pytest

from evalpolicy.adapters import load_runs
from evalpolicy.adapters.jsonl import write_jsonl

from .conftest import make_run


def test_jsonl_roundtrip(tmp_path):
    runs = [
        make_run("e1", [1, 0, 1], meta=[{"lang": "en"}] * 3, fingerprint="v1", epochs=2),
        make_run("e2", [0.5, 0.25], metric="f1"),
    ]
    write_jsonl(tmp_path / "out.jsonl", runs)
    back = {r.key: r for r in load_runs(tmp_path)}
    assert set(back) == {("e1", "acc"), ("e2", "f1")}
    assert back[("e1", "acc")].fingerprint == "v1"
    assert len(back[("e1", "acc")].samples) == 6
    assert back[("e1", "acc")].samples[0].metadata == {"lang": "en"}


def test_empty_directory_is_an_error(tmp_path):
    (tmp_path / "notes.txt").write_text("hi")
    with pytest.raises(ValueError, match="no eval results"):
        load_runs(tmp_path)


def test_lm_eval_samples(tmp_path):
    d = tmp_path / "out" / "my__model"
    d.mkdir(parents=True)
    (d / "results_2026-12-10T08-00-00.123.json").write_text(json.dumps({"model_name": "my/model"}))
    lines = []
    for i in range(4):
        for flt, em in (("strict-match", i % 2), ("flexible-extract", 1)):
            lines.append(
                {
                    "doc_id": i,
                    "filter": flt,
                    "metrics": ["exact_match"],
                    "exact_match": em,
                    "doc_hash": f"h{i}",
                    "resps": [],
                    "doc": {},
                }
            )
    (d / "samples_gsm8k_2026-12-10T08-00-00.123.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    runs = {r.metric: r for r in load_runs(tmp_path)}
    assert set(runs) == {"exact_match,strict-match", "exact_match,flexible-extract"}
    strict = runs["exact_match,strict-match"]
    assert strict.eval_id == "gsm8k" and strict.model == "my/model"
    assert [s.score for s in strict.samples] == [0, 1, 0, 1]
    assert strict.fingerprint.startswith("gsm8k|docs:")


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="current inspect-ai releases fail at eval() time on Python 3.10 (missing acp.helpers)",
)
def test_inspect_log(tmp_path):
    pytest.importorskip("inspect_ai")
    from inspect_ai import Task, eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import ModelOutput
    from inspect_ai.scorer import includes
    from inspect_ai.solver import solver

    @solver
    def canned():
        # Answers without calling a model, so the test needs no network or tokenizer.
        async def solve(state, generate):
            text = "Default output" if state.sample_id != "s0" else "wrong"
            state.output = ModelOutput.from_content("mockllm/model", text)
            return state

        return solve

    ds = [
        Sample(input=f"q{i}", target="Default output", id=f"s{i}", metadata={"lang": "en" if i % 2 else "de"})
        for i in range(6)
    ]
    task = Task(dataset=ds, solver=canned(), scorer=includes(), name="demo_task")
    eval(task, model="mockllm/model", log_dir=str(tmp_path), display="none", epochs=2)

    runs = load_runs(tmp_path)
    assert len(runs) == 1
    r = runs[0]
    assert r.eval_id == "demo_task" and r.metric == "includes" and r.model == "mockllm/model"
    assert len(r.samples) == 12 and len(r.collapse_epochs()) == 6
    assert {s.metadata["lang"] for s in r.samples} == {"en", "de"}
    assert r.fingerprint.startswith("demo_task@")
    scores = {sid: v for sid, (v, _) in r.collapse_epochs().items()}
    assert scores["s0"] == 0.0 and scores["s1"] == 1.0
