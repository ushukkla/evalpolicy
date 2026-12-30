"""Tasks whose correct answer code can check, so judge errors are known exactly.

Every task is generated from a seed. The judge sees the same instruction and response a human
reviewer would see. ``truth`` never sees the judge, and the judge never sees ``truth``. A judge may
only be called wrong about something the instruction says, so each instruction spells out every rule
its checker applies, and each checker applies every rule the instruction spells out.
"""

import ast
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


def _unfence(out):
    return re.sub(r"^```\w*\s*|\s*```$", "", out)


# ---- api: call only methods that exist (the use case evalpolicy started from)


def _api(rng):
    noun = rng.choice(NOUNS)
    others = [n for n in NOUNS if n != noun]
    allowed = sorted(
        {f"{v}_{noun}" for v in rng.sample(VERBS, 3)} | {f"{rng.choice(VERBS)}_{n}" for n in others[:4]}
    )
    prompt = (
        f"Write one short Python test function for the life cycle of a {noun}. It takes one argument, "
        f"`client`. The only methods `client` has are: {', '.join(allowed)}. The response is correct if it is "
        "valid Python, defines exactly one function, calls at least two different methods of `client`, and "
        "never uses a method of `client` that is not on that list. Nothing else about the test matters, and "
        "steps the methods cannot do must be skipped. Reply with code only (a code fence is fine)."
    )
    return prompt, {"allowed": allowed}


def _check_api(out, spec):
    try:
        nodes = list(ast.walk(ast.parse(_unfence(out))))
    except (SyntaxError, ValueError):
        return False
    funcs = [n for n in nodes if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]

    def names(found):
        return {n.attr for n in found if isinstance(n, ast.Attribute) and _is_client(n.value)}

    called = names(n.func for n in nodes if isinstance(n, ast.Call))
    one_client_arg = len(funcs) == 1 and [a.arg for a in funcs[0].args.args] == ["client"]
    return one_client_arg and len(called) >= 2 and names(nodes) <= set(spec["allowed"])


def _is_client(node):
    return isinstance(node, ast.Name) and node.id == "client"


# ---- math: several exact steps


def _math(rng):
    boxes, per, broken = rng.randint(13, 48), rng.randint(17, 96), rng.randint(11, 99)
    price, pct, fee = rng.randint(3, 29), rng.choice([15, 35, 45, 65]), rng.randint(101, 999)
    answer = (boxes * per - broken) * price * (100 - pct) - fee * 100
    if answer <= 0:  # a loss makes "money left" ambiguous
        return _math(rng)
    prompt = (
        f"A shop receives {boxes} boxes with {per} mugs each. {broken} mugs are broken and thrown away. The "
        f"rest are sold at ${price} each with a {pct}% discount. Shipping cost the shop ${fee} in total. How "
        "much money is left after shipping, in dollars? Explain briefly and make the last line "
        "'Answer: <number>' with two decimals (a dollar sign, thousands commas, bold and LaTeX are fine). The response "
        "is correct if that last line has the right number."
    )
    return prompt, {"cents": answer}


def _check_math(out, spec):
    lines = [_plain(x) for x in out.splitlines()]
    last = next((x for x in reversed(lines) if re.search(r"\w", x)), "")
    m = re.fullmatch(r"answer:(-?\d+)\.(\d\d)", last, flags=re.I)
    return bool(m) and int(m[1] + m[2]) == spec["cents"]


def _plain(line):
    """Drop Markdown, LaTeX commands, currency signs and digit grouping."""
    return re.sub(r"\\[a-zA-Z]+|[^\w.:-]", "", line)


# ---- words: an exact count, which reads fine even when wrong


def _words(rng):
    n, topic = rng.randint(18, 45), rng.choice(TOPICS)
    return (
        f"Write one paragraph about {topic} that is exactly {n} words long. Words are "
        "what you get by splitting on spaces, so 'well-known' is one word. Reply with the paragraph only.",
        {"n": n},
    )


def _check_words(out, spec):
    return len(out.split()) == spec["n"] and "\n" not in out


# ---- letter: a constraint that is easy to miss


def _letter(rng):
    letter, topic = rng.choice("bcdfghlmprw"), rng.choice(TOPICS)
    prompt = (
        f"Write a text of at least 8 words about {topic} without using the letter '{letter}' anywhere, in upper "
        "or lower case. Reply with the text only."
    )
    return prompt, {"letter": letter}


def _check_letter(out, spec):
    return len(out.split()) >= 8 and spec["letter"] not in out.lower()


# ---- json: structure plus an internal consistency rule


def _json(rng):
    k, total = rng.randint(4, 7), rng.randint(180, 990)
    prompt = (
        f"Invent a shopping receipt as JSON with the keys 'items' and 'total'. 'items' is a list of exactly {k} "
        "objects with 'name' (string), 'qty' (integer, at least 2) and 'price' (integer dollars for one unit, at least 1). "
        f"The sum of qty times price over all items must be exactly {total}, and 'total' must equal {total}. "
        "Reply with the JSON only (a code fence is fine)."
    )
    return prompt, {"k": k, "total": total}


def _check_json(out, spec):
    try:
        d = json.loads(_unfence(out))
        items = d["items"]
        whole = all(
            type(i["name"]) is str
            and type(i["qty"]) is type(i["price"]) is int
            and i["qty"] >= 2
            and i["price"] >= 1
            for i in items
        )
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
