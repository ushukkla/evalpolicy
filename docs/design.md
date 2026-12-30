# Design notes

## Scope: govern results, don't run models

Eval *runners* are a crowded and mature space (Inspect AI, lm-evaluation-harness, DeepEval, Promptfoo, HELM). Eval *governance* is not. Governance means deciding, across many teams and many evals, whether a model may ship, and leaving a record of why. The closest commercial offering (Confident AI's AI Governance, 2026) is a closed enterprise feature. evalpolicy is runner-agnostic on purpose. The only contract is `EvalRun`: per-item scores with optional metadata and a fingerprint. Teams keep their tools. The platform gets one gate.

## Governance model

* **Layered policies.** `extends` forms a chain from org to team (or org, then division, then team). Merging is field-level: a team override that changes only `value` inherits `min_samples`, `slice_by` and the rest.
* **Tighten-only floors.** Changing a `locked` parent rule is allowed only when the change is monotonically stricter: a higher `>=` threshold, a lower `<=` threshold, a smaller margin, a larger `min_samples`, no removed slices or clusters, and no `waivable` flip. Global settings follow the same rule: a lower α only, and `block` can't become `warn`. Violations raise at load time, so they show up in code review and CI, not in production.
* **Ownership.** `evals:` maps eval ids to owners. A child policy can't re-assign an eval the parent already owns. Reports show the owner of every check, so a failure goes to the right team.
* **Waivers.** Each waiver needs a reason, an approver and an expiry. Expiry is capped by `max_waiver_days`. A waiver on a `waivable: false` rule is rejected, and an expired waiver is ignored with a warning. In every case the gate fails closed.

## Statistics

### Unit of analysis

Repeated epochs of one item are averaged first. They are correlated through the item, so counting them separately inflates `n`. This follows the variance-reduction advice in Miller (2024), *Adding Error Bars to Evals*.

### Intervals

* **Unclustered 0/1 data → Wilson score interval.** Its one-sided test is the score test, which matches the interval exactly. Wald intervals collapse at 0 and 1, and are anti-conservative for n < ~100.
* **Everything else → t interval with a cluster-robust SE** (CR1: `sqrt(C/(C-1) Σ_c (Σ_{i∈c} r_i)²) / n`, with C - 1 df). With no `cluster_by`, every item is its own cluster, and this reduces to the usual `s/√n`.
* **Optional cluster bootstrap** (percentile intervals, shifted-null p-values).

Intervals are reported at level `1 - 2α`, so a bound is exactly the one-sided test. For example, the gate passes `>= 0.9` iff the lower bound is ≥ 0.9.

### Decisions

Each check runs two one-sided tests:

* *pass*: H1 says the requirement holds.
* *fail*: H1 says it is violated.

The verdict is PASS if the pass test rejects and `n ≥ min_samples`. Otherwise it is FAIL if the Holm-adjusted fail test rejects. Otherwise it is INCONCLUSIVE.

**Why no correction on the pass side.** "Ship" means *all* checks hold. Requiring every component test to reject at level α is an intersection-union test (Berger, 1982), and its size is already ≤ α. Bonferroni here would be pure loss of power.

**Why Holm on the fail side.** "Block" needs only *one* check to fail. Across k rules and slices, the chance of at least one false alarm grows with k. Holm controls that family-wise rate and is uniformly more powerful than Bonferroni.

### Regression is paired

Non-regression is a non-inferiority test on per-item differences `d_i = cand_i − base_i`, restricted to shared items. Pairing removes item difficulty variance, which dominates eval variance. The comparison is refused, and the check is INCONCLUSIVE, when the eval fingerprints differ (the measuring stick changed) or when overlap falls below `min_overlap`.

### Planning

INCONCLUSIVE checks report `n_needed ≈ deff · ((z_{1-α} + z_{1-β}) σ / |μ − μ₀|)²`, using the current estimate as the truth and 80% power. `evalpolicy power` does the same calculation before an eval is built.

### Looking early: `method: anytime`

The test is an e-process: wealth that bets against "the requirement is violated" and, if that is true, reaches 1/α with probability at most α *over the whole run* (Ville's inequality). We use the betting construction of Waudby-Smith & Ramdas (2024) with a mixture over 6 constant bet sizes, the approach arXiv:2611.40028 uses for admitting agent skills.

* **Why constant bets.** Adaptive bets are slightly sharper, but then the verdict depends on the order in which a runner logged its items. A gate must give the same answer for the same results.
* **Why not a corrected t-test at K planned looks.** That needs the number of looks fixed in advance. CI re-runs and "let's add 200 more" are not planned.
* **Assumption.** Items arrive in an order unrelated to their scores. Shuffle once.

`--interim` refuses to run when any rule is not `anytime`, because one unsafe rule is enough to void the gate.

### LLM judges: `judge`

Judge error is bias, not noise, so more judged items don't help. Each score is replaced by a pseudo-outcome built from the judge score and, on a random sample, the human label. This is prediction-powered inference with power tuning (PPI++, arXiv:2311.01453).

* **Why per-item pseudo-outcomes.** Clustering, slices, pairing and Holm work on them unchanged, so a judged rule is governed like any other.
* **Why not a sensitivity/specificity correction** (arXiv:2511.21140, arXiv:2601.20913). It needs binary labels and error rates that hold in every slice. PPI needs neither. arXiv:2601.05420 compares both families.
* **Why labels on every candidate.** Judges are more lenient towards stronger models (arXiv:2609.12002), so last release's calibration is biased in exactly the dangerous direction.
* **Small samples.** If 60 labels all agree with the judge, the plug-in variance is zero. We add two pseudo-disagreements to the variance and use `labels - 1` degrees of freedom.
* **Pass rates get a Wilson interval** at the effective sample size `m(1 - m) / SE²`. A useless judge earns no weight, which leaves a plain small sample of labels. There a t interval passes a model at a 0.96 bar about 9% of the time, and more labels barely help. We found this in 0.2.0 with [real judges](../benchmarks/llm_judge/). The price is caution: with 50-100 labels and bars above 0.95, a good model passes less often. Paired differences and non-binary scores keep the t interval.
* **Biased labelling is refused.** Blank labels are an error, because people skip hard items. The plan is a deterministic hash, so nobody can redraw it, and the file omits the judge's score, which would anchor the labeller.

### Reusing a benchmark: `holdout`

This is REUSE (arXiv:2609.33180) turned into a policy rule. If the only thing that leaves the gate is one bit per round, the next candidate can depend on the held-out items only through the past decisions. Round `t` after `p` passes runs at `α / (T · C(t-1, p) · (p+1)(p+2))`. Summed over every possible history, that is at most α.

* **One bit per eval, not per check.** Saying *which* slice failed would leak more, so all checks on a held-out eval share one verdict.
* **Levels get tiny** (about 1e-20 late in life), where a t-test's tail means nothing. Holdout rules therefore always use the finite-sample e-process.
* **Identical re-runs are free.** They reveal nothing new, so CI retries don't use up the benchmark.
* **Any overlap with used items continues the old count.** Renaming a version or dropping items doesn't reset it.
* **What code can't enforce:** items leaking into training data, or someone reading the audit file. A second ledger file would also hide reuse, so keep the ledger under version control. Git shows deletions that the hash chain can't, such as cutting off the last lines.

## Failure modes it deliberately does *not* hide

| Situation | Verdict |
|---|---|
| Eval missing from candidate results | FAIL (fail-closed) |
| Several metrics and the rule names none | ERROR (blocking) |
| No baseline supplied for a regression rule | INCONCLUSIVE |
| Baseline or candidate fingerprints differ | INCONCLUSIVE |
| Path that contains no recognisable results | CLI exit 3 |
| Inspect log where every sample errored | CLI exit 3 |
| Judge rule without enough human labels (overall or in a slice) | INCONCLUSIVE |
| Human label file with blanks, duplicates or unknown items | CLI exit 3 |
| Holdout rule without a ledger | ERROR (blocking) |
| Holdout benchmark past its planned rounds | INCONCLUSIVE |
| Ledger line edited, or removed from the middle | CLI exit 3 |
| `--interim` with a rule that isn't `anytime` | CLI exit 3 |
| Slice below `min_slice_samples` | SKIPPED (shown, non-blocking) |

## Known limitations (v0.2.1)

* Rules without `method: anytime` or `holdout` are still fixed-sample tests. Peeking or re-running until green inflates their α.
* `judge` can't be combined with `anytime` or `holdout`, and needs one output per item (no epochs).
* `judge` intervals are approximate. For 0/1 threshold rules the worst false-pass rate over 150 simulated settings was 5.8% at α = 5%. Regression rules and non-binary scores use a t interval: expect about 5-7% with 100-200 labels, and worse for scores near 0 or 1.
* Metrics are assumed to be per-item means. Corpus-level metrics such as BLEU or F1-over-corpus need a bootstrap adapter.
* Human labels are treated as the truth. Disagreement between people is not modelled.
