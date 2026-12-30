# Can you trust a real LLM judge at a release gate?

Two open-weight models answered 500 generated tasks each, and two open-weight LLM judges graded all 1,000 answers. Code checks every answer, so the truth is known for all of them, not only for a sample. Run on 30 December 2026 through OpenRouter: 3,000 calls, $0.30.

## The cheap judge can't tell a good model from a bad one

| Answers from | True pass rate | Judge: `llama-3.1-8b-instruct` | Judge: `deepseek-v4.1-flash` |
|---|---|---|---|
| `llama-3.1-8b-instruct` | **34.0%** | 50.2% | 33.0% |
| `gpt-oss-20b` | **96.0%** | 55.4% | 96.4% |
| Wrong verdicts, of 1,000 | | **494** | **13** |

The small judge is wrong about as often as a coin. It accepts 53% of the weak model's bad answers and rejects 45% of the strong model's good ones, so a 62-point gap looks like 5 points. The larger judge is nearly right on these tasks. Eleven of its 13 mistakes are on the forbidden-letter tasks.

## What the gate does with each judge

Each cell is the share of 2,000 simulated gates that pass, with 100 true labels. **At the bar** should be at most 5%. **10 points above** should be as high as possible.

| Judge → model | | Raw judge | 100 labels alone | `judge` rule (0.2.1) |
|---|---|---|---|---|
| small → weak model | at the bar | **100%** | 5.9% | 4.4% |
| | 10 points above | 100% | 71% | 72% |
| small → strong model | at the bar | 0% | 1.6% | 0% |
| | 10 points above | **0%** | 98% | 96% |
| large → weak model | at the bar | 1.8% | 5.2% | 3.3% |
| | 10 points above | 99.8% | 71% | **99%** |
| large → strong model | at the bar | 7.7% | 2.1% | 0% |
| | 10 points above | 100% | 98% | **87%** |

* **A bad judge fails in both directions.** On its raw scores, the gate always ships the weak model at a bar it doesn't clear, and never ships the strong model at a bar it clears by 10 points.
* **With the `judge` rule, a bad judge does no harm, but it doesn't help either.** You get about what the labels alone give you.
* **A good judge can more than double what a label is worth.** On the weak model, 100 labels plus the large judge (99%) beat 200 labels alone (95%).
* **Near 100% the rule is cautious.** On the strong model with 100 labels it passes less often than the labels alone (87% against 98%). With 200 labels both reach 100%.

You can't know which judge you have without some true labels. That is what `judge: {min_labels: 100}` asks for.

## This study found a flaw in evalpolicy 0.2.0

With a useless judge and a bar of 0.96, the 0.2.0 `judge` rule passed a model exactly at the bar 9 to 10% of the time, and more labels did not help. When the judge earns no weight, only the labels are left, and a t interval on a small pass/fail sample near 100% is too narrow. Version 0.2.1 uses a Wilson interval at the effective sample size.

The fix was checked on simulated judges, separately from the data that exposed the problem. Over 150 combinations of bar, judge, label count and item count, the worst false-pass rate went from 9.3% to 5.8%, which is within simulation noise of 5% (`interval_check.py`).

## Reproduce

The answers and verdicts are in `data/`, so this needs no API key:

```bash
M="--models meta-llama/llama-3.1-8b-instruct openai/gpt-oss-20b"
J="--judges meta-llama/llama-3.1-8b-instruct deepseek/deepseek-v4.1-flash"
python benchmarks/llm_judge/collect.py $M $J --out benchmarks/llm_judge/data   # rescores, makes no calls
python benchmarks/llm_judge/analyse.py benchmarks/llm_judge/data/scored.jsonl  # matches results.json
```

For a fresh run, set `OPENROUTER_API_KEY` and use a new `--out` folder. It can be resumed, and each stage stops at `--max-cost` dollars (default 1). `--provider openai` works too.

## Limits

* **The tasks are not typical judge work.** They are API-only code, exact arithmetic, exact word counts, a forbidden letter and consistent JSON, chosen because code can check them. Judges are mostly used for tone or helpfulness, where the truth needs people. Don't read these error rates as rates for those.
* **Two judges, two models, one prompt, one run.** The small judge also grades its own answers in one row. A better prompt might help it.
* **The answer key was corrected twice after looking at outputs.** A 50-task pilot led to clearer instructions and stricter checks, and those answers were thrown away. After the full run, the arithmetic checker turned out to reject correct answers written in LaTeX, which the instruction allows. It was fixed and all answers were rescored: 23 changed from wrong to right. Before that fix, the large judge looked too lenient on the strong model.
* **Topic is not checked.** Seven of the large judge's 13 mistakes are forbidden-letter texts it rejected and the key accepts. Some may be off topic, so its true error rate may be a little lower.
* **The gates are resampled** from the 500 tasks, so they show how the rule behaves on this data, not on a new benchmark.
