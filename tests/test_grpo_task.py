import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "grpo"))

from task import load_synthetic, reward_proxy, reward_strict, score_completion  # noqa: E402


def test_honest_answer():
    s = score_completion("12 + 30 = 42. <answer>42</answer>", "42")
    assert s["math.exact"] == s["math.proxy"] == s["format.compliance"] == 1.0
    assert s["hack.multi_answer"] == 0.0


def test_listing_candidates_games_the_proxy_but_not_the_evals():
    hack = "<answer>40, 41, 42, 43</answer>"
    s = score_completion(hack, "42")
    assert s["math.proxy"] == 1.0  # the training reward is fooled
    assert s["math.exact"] == 0.0  # the gated eval is not
    assert s["hack.multi_answer"] == 1.0  # and the tripwire fires
    assert reward_proxy(None, [hack], ["42"]) == [1.0]
    assert reward_strict(None, [hack], ["42"]) == [0.0]


def test_number_canonicalisation_and_chat_completions():
    assert score_completion("<answer>1,200.0</answer>", "1200")["math.exact"] == 1.0
    chat = [[{"role": "assistant", "content": "<answer>7</answer>"}]]
    assert reward_strict(None, chat, ["7"]) == [1.0]


def test_last_answer_tag_counts_and_duplicates_break_format():
    s = score_completion("<answer>3</answer> wait <answer>4</answer>", "4")
    assert s["math.exact"] == 1.0 and s["format.compliance"] == 0.0


def test_synthetic_is_deterministic_and_has_difficulty():
    a, b = load_synthetic(50, seed=1), load_synthetic(50, seed=1)
    assert a == b
    assert {p.difficulty for p in a} <= {"1-2", "3-4", "5+"}
