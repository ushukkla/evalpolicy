# Release-gate study

How often does a gate ship a model it should have blocked? Measured with and without the v0.2 rules.

```bash
python benchmarks/release_gate/study.py     # under a minute, rewrites results.json
```

**Data.** `swebench_verified.json` has the official outcomes of 43 coding agents (June to December 2025) on the 500 SWE-bench Verified tasks, from the public [submissions bucket](https://swe-bench-submissions.s3.amazonaws.com/?prefix=verified/). `fetch_swebench.py` rebuilds it. A task with no evaluation report counts as failed.

**Why a false pass is a fact here.** Each agent's 500 tasks are treated as the whole population, so its true score is known. The gate only sees tasks drawn from it with replacement.

## 1. Looking early

Rule: at most 5 points worse than the baseline agent. The gate looks every 25 tasks and stops at the first verdict.

| Candidate, by true gap to the baseline | t-test, one look at 500 | t-test, peeking | `anytime`, peeking |
|---|---|---|---|
| Just too bad (5 to 8 points worse): share shipped | 1.4% | **15.1%** | 0.4% |
| Clearly fine (2+ points better): share shipped | 100% | 99.8% | 99.1% |
| Clearly fine: median tasks used | 500 | 25 | 75 |
| Clearly bad (15+ points worse): median tasks used | 500 | 25 | 50 |

The savings come from easy calls. Close calls still need the full 500 tasks, or end inconclusive.

## 2. Trusting a lenient grader

The stand-in "judge" is a real cheap check: the patch applies and breaks no existing test. The truth is the hidden tests. **It is not an LLM judge**, so read this as evidence about lenient graders, not about any particular judge. The [LLM judge study](../llm_judge/) tests two real ones.

* It overstates quality by 25 points on average and ranks 145 of 903 agent pairs (16%) the wrong way round.
* For an agent exactly at the bar, the gate ships it 100% of the time on the cheap check, 3.2% after correction with 100 labels.
* For an agent 10 points above the bar: 70% pass after correction, 69% using the 100 labels alone. The correction fixes the bias. This grader is too weak to add much precision.

## 3. Reusing the benchmark (simulation)

A developer tweaks a model for 50 rounds. No tweak ever changes its true quality, which stays exactly 5 points below the baseline: too bad to ship. Each run has 500 tasks.

| Gate | Share of developers who ever get it through |
|---|---|
| One gate, no reuse | 5.4% |
| Scores visible, keep what raises them | 100% |
| Same, with Bonferroni over 50 rounds | 86% |
| `holdout` rule | 0 of 2,000 |

This developer optimises hard against the visible score. Real teams adapt less, so treat 100% and 86% as what *can* happen.

**The price** (items for 80% power, 5-point margin, outcomes differing on 18% of tasks, 50 planned rounds):

| | Round 1 | Round 10, after 5 passes | Round 50, after 25 passes |
|---|---|---|---|
| Model 5 points better | 500 | 900 | 2,100 |
| Equal model | 2,100 | 3,700 | 8,600 |

So a 500-item holdout can only certify clear improvements. Plan fewer rounds, or write more items.
