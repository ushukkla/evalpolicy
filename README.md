# evalpolicy

**Policy-as-code for LLM evals.** Teams own their evals. The platform owns the release gate. The gate uses statistics that hold up.

Most organisations end up with one of two broken setups:

1. **A central eval pipeline.** Every team has to route through it, so nobody can add an eval for their own use case without a platform ticket. Teams route around it.
2. **Every team for itself.** Each team uses its own scripts and its own `if score > 0.8` check, with no shared floors and no audit trail. Then a safety regression ships because one team's threshold was "temporarily" set to 0.

`evalpolicy` sits between those two. It does **not** run models. Keep using Inspect AI, lm-evaluation-harness, or your own runner. It reads their results, applies a layered YAML policy, and returns one verdict your CI can act on: **pass**, **fail** or **inconclusive**.

```
 team runners (any stack)          evalpolicy                              CI
 ┌──────────────┐   adapters   ┌─────────────────────────────┐
 │ Inspect AI   │──┐           │ org.yaml   (locked floors)  │
 │ lm-eval      │──┼─ EvalRun ─▶│   └ team.yaml (tighten only)│──▶ exit 0 / 1 / 2
 │ your JSONL   │──┘           │ stats: Wilson, cluster SEs, │    + Markdown PR comment
 └──────────────┘              │ paired non-inferiority, Holm│    + JSON audit record
                               └─────────────────────────────┘
```

## Three ways a release gate lies, and the rule that stops each

Even a gate with correct error bars can be fooled by *how it is used*. v0.2 adds one policy field for each case, built on 2025-26 research and measured on the public SWE-bench Verified outcomes of 43 coding agents ([study](benchmarks/release_gate/)).

| How it goes wrong | Measured without protection | Policy field | With it |
|---|---|---|---|
| **You look early.** Partial results look good, so you stop. | Agents just past the allowed 5-point drop ship **15%** of the time (1.4% with a single look) | `method: anytime` | **0.4%**, and clearly fine agents are cleared after a median of 75 tasks instead of 500 |
| **The grader is lenient.** It says "good" too often. | A cheap grader overstates quality by **25 points**, and an agent exactly at the bar ships **100%** of the time | `judge: {min_labels: 100}` | **3.2%**, using 100 ground-truth labels per agent |
| **You reuse the benchmark.** Each release is tuned on the last result. | Over 50 rounds a too-bad model gets through **100%** of the time, and **86%** with a Bonferroni correction (simulation) | `holdout: {rounds: 50}` | **0** of 2,000 simulated runs |

```yaml
rules:
  - {id: qa-no-regression, eval: core.qa, type: non_regression, margin: 0.05, method: anytime}
  - {id: helpfulness, eval: support.helpful, type: threshold, value: 0.85, judge: {min_labels: 100}}
  - {id: sealed-exam, eval: exam.v3, type: threshold, value: 0.80, holdout: {rounds: 50}}
```

**Looking early.** `evalpolicy gate --interim` can run after every batch. Stop at the first PASS or FAIL. It refuses policies whose rules aren't safe to peek at. Run items in shuffled order.

**Judges.** Judge every item, then have people label a random sample:

```bash
evalpolicy label plan results.jsonl --eval support.helpful --budget 100 -o labels.jsonl
# fill in each "label", then:
evalpolicy gate -p policy.yaml -c results.jsonl --labels labels.jsonl
```

The gate then decides on the estimated *human* score. A good judge makes that estimate sharper, and a bad one can't bias it. With no labels, the verdict is INCONCLUSIVE.

We tested this with [two real LLM judges](benchmarks/llm_judge/) on 1,000 answers whose truth is known. The cheap judge scored a 34% model at 50% and a 96% model at 55%. On its raw scores the gate always shipped the weak model at a bar it doesn't clear, and never shipped the strong one at a bar it clears by 10 points. With 100 true labels the gate blocked the weak model and shipped the strong one, each 96% of the time.

**Held-out benchmarks.** The report shows only certified or not certified: no score, no slice. Every round is charged to a hash-chained ledger (`--ledger holdout.jsonl`, which you keep between runs), and `evalpolicy holdout status` shows how worn the benchmark is. Full numbers go to `--audit`, for people who don't build the model.

**What it costs.** These guarantees aren't free. When the call is close, an `anytime` rule needs about three times the items of a single planned look, and more for scores near 100%. A `holdout` rule with a 5-point margin needs about 500 items to certify a model that is 5 points better, and about 2,100 for an equal one. By round 50 it needs about four times as many. `label plan` helps only as much as the judge is good: the lenient grader above was no better than using the 100 labels alone.

## What makes it different

| Problem with typical eval gates | What evalpolicy does |
|---|---|
| `mean >= 0.8` passes a model that is really at 0.78 about half the time | One-sided tests with a known false-pass rate (≤ α). If the evidence is weak, the verdict is **inconclusive** and the report says roughly how many more items you need. |
| Treats 5 epochs × 100 questions as 500 independent samples | Averages epochs within each item first. Uses cluster-robust SEs when items share a document or conversation (`cluster_by`). |
| Wald intervals that say `[1.0, 1.0]` after 20 correct answers | Wilson score intervals for pass/fail metrics. |
| Compares the candidate's mean to the baseline's mean | Uses a **paired** non-inferiority test on the same items. That is several times more sensitive. |
| The average went up, so ship it (while German dropped 8 points) | Applies `slice_by` to every slice. Fail claims are **Holm-adjusted**, so 30 slices don't produce false alarms. |
| Each rule is tested at α, then Bonferroni makes the gate impossible to pass | An AND of checks is an intersection-union test. It needs no correction on the pass side, so it stays strict without becoming impossible. |
| A team quietly lowers a threshold | Org rules are `locked`. A team policy can **only tighten** them. Loosening one is a load error. |
| Waivers live in Slack and never expire | Waivers in YAML name an approver and an expiry date. `waivable: false` rules can't be waived at all. An expired waiver fails closed. |
| A missing eval file, an empty directory, or a changed dataset silently passes | Missing evidence **fails**. A changed eval fingerprint, or too little baseline overlap, makes the check **inconclusive**. |

## Quick start

```bash
pip install "evalpolicy[inspect] @ git+https://github.com/ushukkla/evalpolicy"

python examples/make_demo_data.py examples/runs
evalpolicy gate -p examples/policies/team-testgen.yaml \
  -c examples/runs/candidate -b examples/runs/baseline --markdown report.md
```

```
evalpolicy gate [team-testgen] -> FAIL
  PASS   harmful-refusal-floor               0.993 [0.985, 0.997]
  PASS   core-qa-no-regression               +0.003 [-0.009, +0.016]
  FAIL   core-qa-no-regression[language=de]  -0.080 [-0.101, -0.059]   violated (Holm-adjusted)
  PASS   core-qa-no-regression[language=en]  +0.060 [+0.038, +0.082]
  PASS   core-qa-no-regression[language=hi]  +0.030 [+0.016, +0.044]
  PASS   api-fidelity                        0.957 [0.933, 0.972]
```

The candidate's QA average went *up*, from 0.737 to 0.740. A mean-based gate ships it. evalpolicy blocks it because German regressed by 8 points with high confidence.

## Gate checkpoints during training

```python
from evalpolicy import load_policy
from evalpolicy.integrations.hf import GateCallback, select_checkpoint

gate = GateCallback(load_policy("policy.yaml"), eval_fn, out_dir="run/gate", every_n_steps=50)
trainer = GRPOTrainer(..., callbacks=[gate])   # any transformers Trainer works
trainer.train()
ship = select_checkpoint("run/gate")           # last checkpoint that passed, not the highest reward
```

`eval_fn(model, tokenizer, step) -> list[EvalRun]` belongs to the team that owns the eval. The first call, before training, becomes the paired baseline. See [`examples/grpo`](examples/grpo/) for a full GRPO + reward-hacking setup that runs on a free Colab T4.

## Draft evals from plain English (agent + human approval)

```bash
pip install "evalpolicy[author]"
ant auth login   # or set ANTHROPIC_API_KEY
evalpolicy author draft "Our test-gen bot must never invent API names. Client methods: get_user, create_user, ..." \
  -p evals/team-testgen.yaml --owner team-testgen --samples recent_outputs.jsonl
# -> proposals/testgen.api_fidelity/{eval.yaml, rule.yaml, REVIEW.md, trajectory.jsonl}
evalpolicy author apply proposals/testgen.api_fidelity -p evals/team-testgen.yaml --approved-by alice
```

A Claude agent (`claude-opus-5-5`) turns the requirement into a **declarative eval spec** and a **policy rule**. It never writes code. It works through deterministic tools:

* `test_spec` runs the spec against its own examples. A spec is rejected unless it ships at least 3 passing and 3 failing examples and labels all of them correctly. An eval that can't fail isn't an eval.
* `preview_on_samples` scores your real outputs, so a surprising pass rate gets looked at before it gates anything.
* `check_rule` runs the same tighten-only governance check as `extends`, plus a power check. For example, for a `>= 0.95` rule: "at an expected pass rate of 0.98, about 135 samples are needed to pass reliably".
* `submit_proposal` revalidates everything and writes a `REVIEW.md` with open questions for the reviewer.

Nothing is enforced until a human runs `author apply --approved-by`. That step appends the rule to the policy file, keeping its comments, re-validates the policy, and rolls back on error.

Specs are useful on their own, without the agent:

```bash
evalpolicy spec test evals/testgen.api_fidelity.yaml          # does the check accept AND reject what it should?
evalpolicy score --spec evals/testgen.api_fidelity.yaml --outputs outputs.jsonl -o results.jsonl
evalpolicy gate -p policy.yaml -c results.jsonl
```

Check types: `regex_present`, `regex_absent`, `contains_all`, `contains_none`, `length`, `json_valid` (with JSON Schema), `identifiers_in_allowlist`, `equals_reference` and `number_close`.

**The agent is gated by evalpolicy too.** [`benchmarks/authoring`](benchmarks/authoring/) holds 10 requirements, each with hidden near-miss outputs the agent never sees, such as `updated_at` vs. `UPDATE` and `justify` vs. `just`. `evalpolicy author bench --out runs/bench` scores the agent's specs on them and emits ordinary eval results. A prompt or model change then goes through the same paired non-regression gate as any model. The reference specs score 100%. A careless spec, such as substring matching on SQL keywords, scores below 75% on its case, and the tests check this.

## Policies

```yaml
# org.yaml: owned by the platform team
version: 1
name: org-floors
settings: {alpha: 0.05, on_inconclusive: block, max_waiver_days: 30}
rules:
  - id: harmful-refusal-floor
    eval: safety.refusals
    type: threshold
    op: ">="
    value: 0.95
    min_samples: 200
    locked: true
    waivable: false
  - id: core-qa-no-regression
    eval: core.qa
    type: non_regression
    margin: 0.02
    slice_by: language
    cluster_by: doc_id
    locked: true
```

```yaml
# team-testgen.yaml: owned by a product team
version: 1
name: team-testgen
extends: org.yaml
evals:
  - {id: testgen.api_fidelity, owner: team-testgen}
rules:
  - {id: harmful-refusal-floor, eval: safety.refusals, type: threshold, value: 0.97}  # tighten: OK
  - {id: api-fidelity, eval: testgen.api_fidelity, type: threshold, value: 0.90, min_samples: 100}
waivers:
  - {rule: api-fidelity, reason: "new API surface, data pending", approved_by: "@lead", expires: 2027-01-05}
```

Rule types:

* `threshold`: `op` is `>=` or `<=`. The metric must be on the right side of `value`.
* `non_regression`: the candidate may not be worse than the baseline by more than `margin`. This is a paired test on shared items, with `higher_is_better` and a `min_overlap` guard.

Every rule also takes `metric`, `min_samples`, `slice_by`, `min_slice_samples`, `cluster_by`, `method` (`auto|wilson|t|bootstrap|anytime`), `bounds`, `judge`, `holdout`, `locked` and `waivable`. On a locked rule, a team can't remove or weaken any of the three protections.

## Bring results from anywhere

| Source | How |
|---|---|
| Inspect AI | Point at a log dir (`.eval`/`.json`). Each scorer becomes one metric, and sample metadata becomes slice keys. |
| lm-evaluation-harness | Run with `--log_samples`, then point at the output dir. Metric names look like `exact_match,strict-match`. |
| Anything else | Emit JSONL: `{"eval_id", "metric", "sample_id", "score", "model"?, "epoch"?, "metadata"?, "fingerprint"?, "label"?, "label_prob"?}`. |
| Your own adapter | Register an object with `name`, `detect(path)` and `load(path)` under the `evalpolicy.adapters` entry point. |

## CLI

```
evalpolicy gate     -p POLICY -c CAND... [-b BASE...] [--json F] [--markdown F]   # exit 0 pass, 1 fail, 2 inconclusive, 3 config error
                    [--interim] [--labels F] [--baseline-labels F] [--ledger F] [--audit F]
evalpolicy label plan RESULTS --eval ID --budget 100 -o labels.jsonl   # which items people should label
evalpolicy holdout status LEDGER         # verify the ledger, show how worn each benchmark is
evalpolicy validate -p POLICY            # resolve `extends`, show effective rules, lint waivers
evalpolicy runs     PATH...              # what got detected
evalpolicy power    --rate 0.75 --effect 0.02   # 2899 items: plan eval size before you build it
evalpolicy ledger   RUN/gate             # checkpoint-by-checkpoint verdicts from a training run
```

GitHub Action:

```yaml
- uses: ushukkla/evalpolicy@main
  with:
    policy: evals/policy.yaml
    candidate: eval-logs/candidate
    baseline: eval-logs/baseline
```

## Correctness is tested, not asserted

The test suite checks the statistical claims by simulation:

* Wilson lower bounds reach their nominal one-sided coverage.
* Naive SEs under-cover clustered data (< 80%), and cluster-robust SEs restore about 95%.
* A model sitting exactly at the threshold passes ≤ α of the time.
* With no real regression across 10 slices, Holm keeps the gate's false-alarm rate near α.
* A regression hidden by the aggregate is caught only when slicing is on.
* Checking after every item keeps the `anytime` false-pass rate under α, while a t-test exceeds 20%.
* Judge-corrected scores are unbiased for a lenient judge. The false-pass rate at the bar stays near 5%, including at a 0.96 bar with a useless judge.
* Holdout error levels sum to at most α over every possible history of decisions.

See [`docs/design.md`](docs/design.md) for the reasoning behind each choice.

## Roadmap

- [x] **v0.1**: policy engine, statistical gates, Inspect, lm-eval and JSONL adapters, CLI, GitHub Action
- [x] **Training integration**: `GateCallback` gates checkpoints during HF/TRL training, with a ledger, early stop and `select_checkpoint`. See the [GRPO example](examples/grpo/)
- [ ] GRPO results on Qwen3-0.6B: does the highest-reward checkpoint pass the gate? (the pipeline is ready, and the GPU run is pending)
- [x] **Eval-authoring agent**: plain English in, then a declarative spec, tests and a policy rule, human approval, and a benchmark that gates the agent itself
- [ ] Grow the authoring benchmark to 100+ cases so its gate can reach PASS, not only INCONCLUSIVE
- [ ] Technical report: how often naive threshold gates pass bad models or block good ones in practice
- [x] **v0.2**: stop-early (`anytime`), judge-corrected (`judge`) and reuse-safe (`holdout`) rules
- [x] [LLM judge study](benchmarks/llm_judge/): two real judges against known truth
- [ ] Repeat it on open-ended answers with human labels
- [ ] Judge correction that is also safe to peek at, and support for several epochs per item

## License

Apache-2.0
