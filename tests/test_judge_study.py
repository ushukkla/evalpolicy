"""The study pipeline, checked offline with stand-in models (no results come from here)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "benchmarks/llm_judge"))
import analyse
import collect
import tasks

GOOD = {
    "api": lambda s: "def test_x(client):\n" + "\n".join(f"    client.{m}()" for m in s["allowed"][:2]),
    "math": lambda s: f"Steps.\n**Answer: ${s['cents'] / 100:,.2f}**",
    "words": lambda s: " ".join(["word"] * s["n"]),
    "letter": lambda s: "xxx " * 8,
    "json": None,
}


def _good(t):
    if t.family != "json":
        return GOOD[t.family](t.spec)
    k, total = t.spec["k"], t.spec["total"]
    items = [{"name": "a", "qty": 2, "price": 1} for _ in range(k - 2)]
    rest = total - 2 * (k - 2)
    odd = 3 if rest % 2 else 2
    items += [{"name": "b", "qty": odd, "price": 1}, {"name": "c", "qty": 2, "price": (rest - odd) // 2}]
    return "```json\n" + json.dumps({"items": items, "total": total}) + "\n```"


def test_truth_accepts_right_answers_and_rejects_near_misses():
    ts = tasks.make_tasks(200, seed=1)
    assert ts == tasks.make_tasks(200, seed=1)
    for t in ts:
        assert t.truth(_good(t)), t
        assert not t.truth("")
    by = {t.family: t for t in ts}
    assert not by["api"].truth(_good(by["api"]) + "\n    client.invented_call()")
    assert not by["api"].truth(_good(by["api"]).replace("test_x", "test x"))
    assert not by["api"].truth(_good(by["api"]) + "\ndef test_y(client):\n    pass")
    assert not by["math"].truth(_good(by["math"]) + "\nHope this helps!")
    assert not by["words"].truth(_good(by["words"]) + " extra")
    assert not by["letter"].truth("word " * 9 + by["letter"].spec["letter"].upper())
    assert not by["math"].truth(f"Answer: {by['math'].spec['cents'] / 100 + 1:.2f}")
    assert not by["json"].truth(_good(by["json"]).replace('"qty": 2', '"qty": 4', 1))


@pytest.mark.parametrize(
    "text,want",
    [
        ('Fine. {"pass": true, "confidence": 0.9}', (True, 0.9)),
        ('{"pass": true} wait {"pass": false, "confidence": 7}', (False, 1.0)),
        ('{"pass": "yes"}', None),
        ("no verdict", None),
    ],
)
def test_parse_verdict(text, want):
    assert collect.parse_verdict(text) == want


def test_collect_resumes_and_scores(tmp_path, monkeypatch):
    ts = {t.prompt: t for t in tasks.make_tasks(20)}
    calls = []

    def fake(model, prompt, max_tokens, provider):
        calls.append(model)
        if len(calls) == 30:
            raise RuntimeError("network")
        text = _good(ts[prompt]) if model == "m" else '{"pass": true, "confidence": 0.8}'
        return {"text": text, "finish": "stop", "served_by": model, "cost": 0.0}

    monkeypatch.setattr(collect, "chat", fake)
    monkeypatch.setattr(
        sys, "argv", ["x", "--models", "m", "--judges", "j", "--n", "20", "--out", str(tmp_path)]
    )
    with pytest.raises(SystemExit, match="Re-run"):
        collect.main()
    collect.main()
    assert len(calls) == 41  # 20 answers + 20 verdicts + the one failed call
    rows = [json.loads(x) for x in (tmp_path / "scored.jsonl").read_text().splitlines()]
    assert len(rows) == 20 and all(r["truth"] == r["verdict"] == 1 for r in rows)


def test_fatal_errors_and_cost_limit_stop_early(tmp_path):
    def bad_key(i):
        raise collect.Fatal("HTTP 401")

    with pytest.raises(SystemExit, match="401"):
        collect.run(tmp_path / "a", {str(i): (i,) for i in range(50)}, bad_key, 1, 1.0)
    n = []

    def pricey(i):
        n.append(i)
        return {"cost": 0.3}

    with pytest.raises(SystemExit, match="limit"):
        collect.run(tmp_path / "b", {str(i): (i,) for i in range(50)}, pricey, 1, 1.0)
    assert len(n) == 4


def test_analysis_separates_raw_and_corrected_gates():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(500):
        y = int(rng.random() < 0.6)
        rows.append({"judge": "j", "model": "m", "family": "f", "truncated": False, "truth": y})
        rows[-1]["verdict"] = 1 if y or rng.random() < 0.5 else 0
    r = analyse.summarise(rows, [100], 60)["results"][0]
    assert r["accepts_bad_answers"] == pytest.approx(0.5, abs=0.08)
    gates = r["gate_pass_rates"]["100_labels"]["at_true_rate"]
    assert gates["raw_judge"] > 0.95
    assert gates["corrected"] < 0.2


def test_cost_from_token_usage():
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
    assert collect._cost("gpt-4o-mini", usage) == pytest.approx(0.75)
    assert collect._cost("any/model", {"cost": 0.2}) == 0.2


@pytest.mark.parametrize(
    "line",
    [
        r"**Answer: \(\$5,732.75\)**",
        r"Answer: \textbf{\$5,732.75}",
        r"Answer: $\mathbf{\$5{,}732.75}$",
        "\\[\n\\boxed{\\text{Answer: }\\$5\\,732.75}\n\\]",
        "> **Answer: 5732.75**",
    ],
)
def test_math_truth_ignores_formatting(line):
    """Real answers that an earlier version of the checker wrongly marked as wrong."""
    assert tasks._check_math("Work.\n" + line, {"cents": 573275})
    assert not tasks._check_math("Work.\n" + line, {"cents": 573276})
    assert not tasks._check_math("Work.\n" + line.replace("732.75", "733"), {"cents": 573300})
