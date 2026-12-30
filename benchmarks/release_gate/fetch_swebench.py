"""Rebuild ``swebench_verified.json`` from the public SWE-bench submissions bucket (~1 min).

Per agent and task it keeps two bits from the official evaluation report:

* ``resolved``: hidden tests pass. The ground truth.
* ``no_break``: the patch applies and the tests that passed before still pass. A cheap,
  lenient check that a team might use as a stand-in for the real one.

    pip install requests && python benchmarks/release_gate/fetch_swebench.py
"""

import json
import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BUCKET = "https://swe-bench-submissions.s3.amazonaws.com"
SINCE = "20250616"  # recent agents only
MIN_REPORTS = 450  # skip submissions with incomplete logs

http = requests.Session()
http.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=40, max_retries=4))


def listing(prefix, **extra):
    token = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000", **extra}
        if token:
            params["continuation-token"] = token
        r = http.get(BUCKET, params=params, timeout=30)
        r.raise_for_status()
        yield r.text
        m = re.search(r"<NextContinuationToken>([^<]*)", r.text)
        if not m:
            return
        token = m.group(1)


def submissions():
    pages = "".join(listing("verified/", delimiter="/"))
    names = re.findall(r"<Prefix>verified/([^<]+)/</Prefix>", pages)
    return sorted(n for n in names if n[:8] >= SINCE)


def report_keys(name):
    pages = "".join(listing(f"verified/{name}/logs/"))
    return re.findall(r"<Key>([^<]*/report\.json)</Key>", pages)


def outcome(key):
    r = http.get(f"{BUCKET}/{urllib.parse.quote(key)}", timeout=30)
    r.raise_for_status()
    rep, task = r.json(), key.split("/")[-2]
    rep = rep.get(task, rep)  # some submissions nest the report under the task id
    p2p = rep.get("tests_status", {}).get("PASS_TO_PASS", {})
    no_break = bool(rep.get("patch_successfully_applied")) and not p2p.get("failure")
    return key.split("/")[1], task, bool(rep["resolved"]), no_break


def main():
    with ThreadPoolExecutor(40) as pool:
        keys = [k for ks in pool.map(report_keys, submissions()) if len(ks) >= MIN_REPORTS for k in ks]
        rows = list(pool.map(outcome, keys))
    tasks = sorted({t for _, t, _, _ in rows})
    index = {t: i for i, t in enumerate(tasks)}
    agents = {}
    for name, task, resolved, no_break in rows:
        # No report means the agent produced no usable patch: both bits stay 0.
        a = agents.setdefault(name, {k: ["0"] * len(tasks) for k in ("resolved", "no_break")})
        a["resolved"][index[task]] = str(int(resolved))
        a["no_break"][index[task]] = str(int(no_break))
    out = {
        "source": f"{BUCKET}/?prefix=verified/",
        "tasks": tasks,
        "agents": {n: {k: "".join(v) for k, v in a.items()} for n, a in sorted(agents.items())},
    }
    path = Path(__file__).with_name("swebench_verified.json")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(agents)} agents x {len(tasks)} tasks -> {path}")


if __name__ == "__main__":
    main()
