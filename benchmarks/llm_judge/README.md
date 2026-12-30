# Real LLM judge study (pipeline ready, no results yet)

How wrong is a real LLM judge, and does the `judge` rule fix the gate?

Two models answer 500 generated tasks (API-only code, exact arithmetic, exact word counts, a forbidden letter, consistent JSON). Code checks every answer, so the truth is known for all of them. A real LLM judge grades the same answers without seeing that truth. `analyse.py` then compares gates on the raw judge, on 100 true labels alone, and on the judge corrected with those labels.

```bash
export OPENAI_API_KEY=...
python benchmarks/llm_judge/collect.py --models gpt-4o-mini gpt-5.4-nano --judges gpt-4o-mini gpt-6-luna --out runs/judge   # resumable
python benchmarks/llm_judge/analyse.py runs/judge/scored.jsonl
```

Add `--provider openrouter` to use OpenRouter instead. Each stage stops at `--max-cost` dollars (default 1). Tasks whose truth code can check are not the open-ended ones where judges are used most, so results here won't cover taste, tone or helpfulness.
