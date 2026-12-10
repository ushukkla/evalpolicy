"""GRPO post-training with evalpolicy gating every checkpoint.

Free Colab T4 (about 2-3 h):
    python examples/grpo/train.py --model Qwen/Qwen3-0.6B --reward proxy --out runs/proxy
    python examples/grpo/train.py --model Qwen/Qwen3-0.6B --reward strict --out runs/strict

CPU smoke test (no downloads, tiny random model, about a minute):
    python examples/grpo/train.py --tiny --source synthetic --max-steps 4 --eval-every 2 \
        --n-eval 24 --n-train 64 --out /tmp/grpo-smoke

The run directory ends up with:
    gate/ledger.jsonl       one line per gated checkpoint (verdict, estimates, train metrics)
    gate/report_*.json      full evalpolicy report per checkpoint
    gate/step_*.jsonl       raw per-item eval results (re-gate later with `evalpolicy gate`)
    checkpoint-*/           model or LoRA weights at each gated step
    summary.json            which checkpoint the gate selects vs. highest training reward
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from task import REWARDS, load_problems, make_eval_fn, reward_format, to_train_dataset  # noqa: E402

from evalpolicy import load_policy  # noqa: E402
from evalpolicy.integrations.hf import GateCallback, best_by_metric, read_ledger, select_checkpoint  # noqa: E402

HERE = Path(__file__).parent


def build_tiny():
    """A randomly initialised ~1M-parameter Qwen2 model and a byte-level BPE tokenizer
    trained on the fly, so the whole loop can be exercised offline."""
    from task import SYSTEM, load_synthetic
    from tokenizers import ByteLevelBPETokenizer
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    corpus = [SYSTEM] + [p.question for p in load_synthetic(500)] + ["<answer>42</answer>"] * 50
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(corpus, vocab_size=600, special_tokens=["<|endoftext|>"])
    tok = PreTrainedTokenizerFast(
        tokenizer_object=bpe._tokenizer, eos_token="<|endoftext|>", pad_token="<|endoftext|>"
    )
    cfg = Qwen2Config(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=1024,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        tie_word_embeddings=True,
    )
    return Qwen2ForCausalLM(cfg), tok


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--tiny", action="store_true", help="tiny random model, offline (smoke test)")
    ap.add_argument("--source", choices=["gsm8k", "synthetic"], default="gsm8k")
    ap.add_argument("--reward", choices=sorted(REWARDS), default="proxy")
    ap.add_argument("--policy", default=str(HERE / "policy.yaml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=250)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-completion", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lora-r", type=int, default=16, help="0 = full fine-tune")
    ap.add_argument("--stop-after-failures", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    import torch
    from trl import GRPOConfig, GRPOTrainer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cuda = torch.cuda.is_available()

    if a.tiny:
        model, tok = build_tiny()
        model_name = "tiny-random"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.model)
        dtype = (
            (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
        )
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype)
        model_name = a.model
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    peft_config = None
    if a.lora_r and not a.tiny:
        from peft import LoraConfig

        peft_config = LoraConfig(
            r=a.lora_r,
            lora_alpha=2 * a.lora_r,
            lora_dropout=0.0,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )

    train = load_problems(a.source, "train", a.n_train, a.seed)
    heldout = load_problems(a.source, "test", a.n_eval, a.seed)
    eval_fn = make_eval_fn(
        heldout,
        max_new_tokens=a.max_completion,
        batch_size=a.eval_batch,
        model_name=model_name,
        source=a.source,
    )

    gate = GateCallback(
        load_policy(a.policy),
        eval_fn,
        out_dir=out / "gate",
        every_n_steps=a.eval_every,
        stop_after_failures=a.stop_after_failures,
        tokenizer=tok,
    )

    use_bf16 = bool(cuda and torch.cuda.is_bf16_supported())
    cfg = GRPOConfig(
        output_dir=str(out),
        max_steps=a.max_steps,
        learning_rate=a.lr,
        per_device_train_batch_size=a.batch_size,
        num_generations=a.num_generations,
        max_completion_length=a.max_completion,
        temperature=1.0,
        beta=0.0,
        logging_steps=max(1, min(10, a.eval_every)),
        save_steps=a.eval_every,
        save_strategy="steps",
        report_to="none",
        seed=a.seed,
        bf16=use_bf16,
        fp16=bool(cuda and not use_bf16),
        use_cpu=not cuda,
        gradient_checkpointing=bool(cuda and not a.tiny),
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[REWARDS[a.reward], reward_format],
        args=cfg,
        train_dataset=to_train_dataset(train, tok),
        processing_class=tok,
        peft_config=peft_config,
        callbacks=[gate],
    )
    trainer.train()

    ledger = read_ledger(out / "gate")
    summary = {
        "model": model_name,
        "reward": a.reward,
        "steps": [r["step"] for r in ledger if r.get("role") == "checkpoint"],
        "verdicts": {r["step"]: r["verdict"] for r in ledger if r.get("role") == "checkpoint"},
        "gate_selects": select_checkpoint(ledger),
        "highest_train_reward": best_by_metric(ledger, "reward"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
