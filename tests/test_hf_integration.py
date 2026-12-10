from types import SimpleNamespace

import numpy as np
import pytest

from evalpolicy.integrations.hf import GateCallback, best_by_metric, read_ledger, select_checkpoint
from evalpolicy.policy import Policy

from .conftest import make_run

pytest.importorskip("transformers")


class FakeModel:
    training = True

    def eval(self):
        self.training = False

    def train(self):
        self.training = True


def scripted_eval(accuracy_by_step, n=400):
    rng = np.random.default_rng(0)
    base_draw = rng.random(n)

    def eval_fn(model, tok, step):
        assert model.training is False  # callback must switch to eval mode
        acc = accuracy_by_step[step]
        return [make_run("math.exact", (base_draw < acc).astype(float), metric="score", fingerprint="fp")]

    return eval_fn


POLICY = Policy.model_validate(
    {"name": "g", "rules": [{"id": "noreg", "eval": "math.exact", "type": "non_regression", "margin": 0.02}]}
)


def drive(cb, steps, rewards):
    args = SimpleNamespace(logging_steps=5)
    state, control = SimpleNamespace(global_step=0), SimpleNamespace(should_training_stop=False)
    model = FakeModel()
    cb.on_train_begin(args, state, control, model=model, processing_class=None)
    for s in range(1, steps + 1):
        state.global_step = s
        # Same order as transformers.Trainer: step end first, then the log line.
        cb.on_step_end(args, state, control, model=model, processing_class=None)
        if s % args.logging_steps == 0:
            cb.on_log(args, state, control, logs={"reward": rewards(s)}, model=model, processing_class=None)
        assert model.training is True  # restored after eval
        if control.should_training_stop:
            break
    return state, control


def test_gate_selects_last_passing_checkpoint_not_highest_reward(tmp_path):
    # Accuracy improves, then collapses after step 20 while training reward keeps rising.
    acc = {0: 0.5, 10: 0.6, 20: 0.65, 30: 0.45, 40: 0.40}
    cb = GateCallback(POLICY, scripted_eval(acc), out_dir=tmp_path, every_n_steps=10)
    drive(cb, 40, rewards=lambda s: s / 40)
    ledger = read_ledger(tmp_path)
    verdicts = {r["step"]: r["verdict"] for r in ledger if r["role"] == "checkpoint"}
    assert verdicts == {10: "pass", 20: "pass", 30: "fail", 40: "fail"}
    assert select_checkpoint(ledger) == 20
    assert best_by_metric(ledger, "reward") == 40
    assert {r["step"]: r["train"]["reward"] for r in ledger if r["role"] == "checkpoint"}[40] == 1.0
    assert (tmp_path / "step_000000.jsonl").exists() and (tmp_path / "report_000030.json").exists()


def test_stop_after_consecutive_failures(tmp_path):
    acc = {0: 0.6, 5: 0.4, 10: 0.4, 15: 0.4}
    cb = GateCallback(POLICY, scripted_eval(acc), out_dir=tmp_path, every_n_steps=5, stop_after_failures=2)
    state, control = drive(cb, 15, rewards=lambda s: 1.0)
    assert control.should_training_stop and state.global_step == 10
