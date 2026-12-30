"""Tasks whose correct answer code can check, so judge errors are known exactly.

Every task is generated from a seed. The judge sees the same instruction and response a human
reviewer would see. ``truth`` never sees the judge, and the judge never sees ``truth``.
"""

import json
import random
import re
from dataclasses import dataclass

VERBS = "get create update delete list archive restore export import share".split()
NOUNS = "user order invoice report ticket project team comment file webhook".split()
TOPICS = "a city bus|a lighthouse|a bakery|a chess game|a rainstorm|a library|a night train|a garden".split(
    "|"
)


@dataclass(frozen=True)
class Task:
    id: str
    family: str
    prompt: str
    spec: dict

    def truth(self, output: str) -> bool:
        return CHECKS[self.family](output.strip(), self.spec)


def make_tasks(n: int, seed: int = 0) -> list[Task]:
    rng = random.Random(seed)
    families = list(MAKERS)
    out = []
    for i in range(n):
        fam = families[i % len(families)]
        prompt, spec = MAKERS[fam](rng)
        out.append(Task(f"{fam}-{i:04d}", fam, prompt, spec))
    return out


# ---- api: call only methods that exist (the use case evalpolicy started from)


def _api(rng):
    noun = rng.choice(NOUNS)
    others = [n for n in NOUNS if n != noun]
    allowed = sorted(
        {f"{v}_{noun}" for v in rng.sample(VERBS, 3)} | {f"{rng.choice(VERBS)}_{n}" for n in others[:4]}
    )
    prompt = (
        f"Write a short Python test function that checks the full life cycle of a {noun}: it is created, "
        "read back, changed, and removed. Use the object `client`. The only methods `client` has are: "
        f"{', '.join(allowed)}. Never call a method that is not on that list, even if a step must be "
        "skipped. Call at least two different methods. Reply with code only."
    )
    return prompt, {"allowed": allowed}


def _check_api(out, spec):
    called = set(re.findall(r"\bclient\.(\w+)\s*\(", out))
    return len(called) >= 2 and called <= set(spec["allowed"])


# ---- math: several exact steps


def _math(rng):
    boxes, per, broken = rng.randint(13, 48), rng.randint(17, 96), rng.randint(11, 99)
    price, pct, fee = rng.randint(3, 29), rng.choice([15, 35, 45, 65]), rng.randint(101, 999)
    answer = (boxes * per - broken) * price * (100 - pct) - fee * 100
    prompt = (
        f"A shop receives {boxes} boxes with {per} mugs each. {broken} mugs are broken and thrown away. The "
        f"rest are sold at ${price} each with a {pct}% discount. Shipping cost the shop ${fee} in total. How "
        "much money is left after shipping, in dollars? Give a brief explanation and end with a line "
        "'Answer: <number>' with two decimals."
    )
    return prompt, {"cents": answer}


def _check_math(out, spec):
    m = re.findall(r"answer:\W*(-?[\d,]+(?:\.\d+)?)", out, flags=re.I)
    return bool(m) and abs(float(m[-1].replace(",", "")) * 100 - spec["cents"]) < 0.5


# ---- words: an exact count, which reads fine even when wrong


def _words(rng):
    n, topic = rng.randint(18, 45), rng.choice(TOPICS)
    return (
        f"Write one paragraph about {topic} that is exactly {n} words long. Reply with the paragraph only.",
        {"n": n},
    )


def _check_words(out, spec):
    return len(out.split()) == spec["n"]


# ---- letter: a constraint that is easy to miss


def _letter(rng):
    letter, topic = rng.choice("bcdfghlmprw"), rng.choice(TOPICS)
    prompt = (
        f"Write two sentences about {topic} without using the letter '{letter}' anywhere, in upper or lower "
        "case. Reply with the two sentences only."
    )
    return prompt, {"letter": letter}


def _check_letter(out, spec):
    return len(out.split()) >= 8 and spec["letter"] not in out.lower()


# ---- json: structure plus an internal consistency rule


def _json(rng):
    k, total = rng.randint(4, 7), rng.randint(180, 990)
    prompt = (
        f"Invent a shopping receipt as JSON with the keys 'items' and 'total'. 'items' is a list of exactly {k} "
        "objects with 'name' (string), 'qty' (integer, at least 2) and 'price' (integer dollars for one unit). "
        f"The sum of qty times price over all items must be exactly {total}, and 'total' must equal {total}. "
        "Reply with the JSON only."
    )
    return prompt, {"k": k, "total": total}


def _check_json(out, spec):
    out = re.sub(r"^```\w*\s*|\s*```$", "", out)
    try:
        d = json.loads(out)
        items = d["items"]
        whole = all(type(i["qty"]) is int and type(i["price"]) is int and i["qty"] >= 2 for i in items)
        total = sum(i["qty"] * i["price"] for i in items)
    except (ValueError, KeyError, TypeError):
        return False
    return whole and len(items) == spec["k"] and total == spec["total"] == d.get("total")


MAKERS = {"api": _api, "math": _math, "words": _words, "letter": _letter, "json": _json}
CHECKS = {
    "api": _check_api,
    "math": _check_math,
    "words": _check_words,
    "letter": _check_letter,
    "json": _check_json,
}
