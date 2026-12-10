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

## Failure modes it deliberately does *not* hide

| Situation | Verdict |
|---|---|
| Eval missing from candidate results | FAIL (fail-closed) |
| Several metrics and the rule names none | ERROR (blocking) |
| No baseline supplied for a regression rule | INCONCLUSIVE |
| Baseline or candidate fingerprints differ | INCONCLUSIVE |
| Path that contains no recognisable results | CLI exit 3 |
| Inspect log where every sample errored | CLI exit 3 |
| Slice below `min_slice_samples` | SKIPPED (shown, non-blocking) |

## Known limitations (v0.1)

* Fixed-sample tests only. Peeking and re-running until green inflates α. Sequential (always-valid) tests are on the roadmap.
* Metrics are assumed to be per-item means. Corpus-level metrics such as BLEU or F1-over-corpus need a bootstrap adapter.
* LLM-judge noise is treated as part of item variance. Explicit judge-calibration rules are planned.
