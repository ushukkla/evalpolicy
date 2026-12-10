import json
import runpy
import sys
from pathlib import Path

from click.testing import CliRunner

from evalpolicy.cli import main

EX = Path(__file__).parent.parent / "examples"


def _demo(tmp_path):
    sys.argv = ["make_demo_data.py", str(tmp_path / "runs")]
    runpy.run_path(str(EX / "make_demo_data.py"), run_name="__main__")
    return tmp_path / "runs"


def test_demo_gate_catches_hidden_german_regression(tmp_path):
    runs = _demo(tmp_path)
    out = tmp_path / "report.json"
    md = tmp_path / "report.md"
    res = CliRunner().invoke(
        main,
        [
            "gate",
            "-p",
            str(EX / "policies/team-testgen.yaml"),
            "-c",
            str(runs / "candidate"),
            "-b",
            str(runs / "baseline"),
            "--json",
            str(out),
            "--markdown",
            str(md),
        ],
    )
    assert res.exit_code == 1, res.output
    rep = json.loads(out.read_text())
    verdicts = {c["name"]: c["verdict"] for c in rep["checks"]}
    assert verdicts["core-qa-no-regression"] == "pass"
    assert verdicts["core-qa-no-regression[language=de]"] == "fail"
    assert rep["lineage"] == ["org-floors", "team-testgen"]
    assert "❌" in md.read_text()


def test_loosened_policy_is_a_config_error(tmp_path):
    runs = _demo(tmp_path)
    res = CliRunner().invoke(
        main,
        ["gate", "-p", str(EX / "policies/team-testgen-loosened.yaml"), "-c", str(runs / "candidate")],
    )
    assert res.exit_code == 3
    assert "margin widened" in res.output


def test_power():
    res = CliRunner().invoke(main, ["power", "--rate", "0.75", "--effect", "0.02"])
    assert res.exit_code == 0 and res.output.startswith("2899 items")
