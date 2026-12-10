# Authoring-agent benchmark

`cases.yaml` has 10 requirements. Each one comes with:

* `requirement` and `owner`: the only things the agent sees.
* `hidden`: labelled outputs, never shown to the agent. Most are near-misses, such as `updated_at` vs. `UPDATE`, `justify` vs. `just`, `arr[i]` vs. `[1]`, or a phone-like order number. These are the cases where a plausible but careless check goes wrong.
* `gold`: a reference spec. It proves that every hidden label can be reached with the spec DSL (`pytest` checks that the gold specs score 100%).

```bash
evalpolicy author bench --gold --out runs/bench-gold          # sanity: the benchmark itself
evalpolicy author bench --out runs/bench-opus                 # the agent (needs Claude API access)
evalpolicy gate -p benchmarks/authoring/policy.yaml \
  -c runs/bench-opus/results.jsonl -b runs/bench-gold/results.jsonl
```

With 10 cases, most verdicts are honestly INCONCLUSIVE. The policy warns instead of blocking until the benchmark grows. `evalpolicy power` shows how many cases a given margin needs.
