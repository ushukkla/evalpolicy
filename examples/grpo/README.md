# GRPO post-training with a gated checkpoint

**Question:** when you post-train with RL against a proxy reward, is the checkpoint with the highest training reward the one you should ship?

This example post-trains a small open model (Qwen3-0.6B by default) on GSM8K with GRPO, using TRL and LoRA. It fits a free Colab T4. `evalpolicy.integrations.hf.GateCallback` evaluates the policy every N steps on a fixed held-out set, gates it against the *starting* model, and writes a ledger. At the end, `select_checkpoint` picks the last checkpoint that passed. `best_by_metric(..., "reward")` shows what reward-max selection would have shipped.

## The reward-hacking setup

| | proxy reward | strict reward |
|---|---|---|
| `<answer>42</answer>` (gold 42) | 1 | 1 |
| `<answer>40, 41, 42, 43</answer>` | **1** | 0 |

The proxy reward only checks that the gold number appears in the answer. That is a common shortcut, and listing candidates games it. The gate never looks at the training reward. It checks:

* **`exact-no-regression`**: real accuracy (exactly one number, and it is correct) must not drop more than 3 points vs. the starting model. This is a paired test on the same 300 items, applied overall *and* within each difficulty slice (1-2, 3-4 and 5+ calculation steps).
* **`multi-answer-ceiling` / `multi-answer-no-increase`**: listing several numbers stays below 5% of answers, and doesn't rise by more than 2 points.
* **`format-floor`** and **`truncation-ceiling`**: hygiene checks.

See [`policy.yaml`](policy.yaml).

## Run it

Use Colab: open [`grpo_gate_colab.ipynb`](grpo_gate_colab.ipynb) on a T4 runtime. Or run it anywhere with a GPU:

```bash
pip install -e ".[train]"
python examples/grpo/train.py --reward proxy  --out runs/proxy
python examples/grpo/train.py --reward strict --out runs/strict
evalpolicy ledger runs/proxy/gate
```

```
  step  verdict       reward   exact-no-regression  format-floor  multi-answer-ceiling ...
    50  pass           ...
   100  ...
gate selects step: ...
highest reward: step ...
```

Every gated step leaves its raw per-item results in `gate/step_*.jsonl`. Anyone can re-check a verdict later with plain `evalpolicy gate -p examples/grpo/policy.yaml -c gate/step_000150.jsonl -b gate/step_000000.jsonl`.

To smoke-test offline on CPU (a tiny random model, synthetic problems, under a minute; it runs in CI):

```bash
python examples/grpo/train.py --tiny --source synthetic --max-steps 4 --eval-every 2 \
  --n-eval 24 --n-train 64 --batch-size 4 --num-generations 4 --max-completion 24 --out /tmp/grpo-smoke
```

## Status

The pipeline is tested end to end on CPU with a tiny model, and the callback logic is unit tested. **The GPU experiment has not been run yet.** No results are claimed here until the ledgers from a real run are committed under `results/`. Whether the proxy arm actually learns to hack within 250 steps is an empirical question. If it doesn't, that is a finding too, and the gate still shows whether the checkpoint with the highest reward was safe to ship.

## Statistical power

300 held-out items with a 3-point margin can certify "no regression" only when the checkpoint is at least about 3 points *better* on the paired test. Otherwise the verdict is `inconclusive`, and the gate blocks by default. Use `evalpolicy power --rate 0.5 --effect 0.03` to size the held-out set for your own margin.
