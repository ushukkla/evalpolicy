import json

import pytest
from click.testing import CliRunner

from evalpolicy.bench import gold_spec, hidden_accuracy, load_cases
from evalpolicy.cli import main
from evalpolicy.spec import EvalSpec, SpecError, parse_spec, run_spec_tests, score

API_SPEC = """
version: 1
id: testgen.api_fidelity
owner: team-testgen
description: Only real client methods.
checks:
  - type: identifiers_in_allowlist
    pattern: "client\\\\.(\\\\w+)\\\\("
    allowlist: [get_user, create_user]
tests:
  - {output: "client.get_user(1)", expect: 1}
  - {output: "x = 1", expect: 1}
  - {output: "client.create_user(name='a')", expect: 1}
  - {output: "client.fetch_user(1)", expect: 0}
  - {output: "client.get_users()", expect: 0}
  - {output: "client.get_user(1); client.nope()", expect: 0}
"""


def test_spec_parses_and_tests_pass():
    s = parse_spec(API_SPEC)
    rep = run_spec_tests(s, min_each=3)
    assert rep.ok, rep


def test_spec_without_negative_examples_is_rejected():
    s = parse_spec(API_SPEC.split('  - {output: "client.fetch_user')[0])
    rep = run_spec_tests(s, min_each=3)
    assert not rep.ok and "failing test examples" in rep.problems[0]


def test_bad_regex_and_unknown_fields_are_load_errors():
    with pytest.raises(SpecError, match="invalid regex"):
        parse_spec("id: a\nowner: b\ndescription: c\nchecks: [{type: regex_absent, pattern: '('}]")
    with pytest.raises(SpecError, match="capturing group"):
        parse_spec(
            "id: a\nowner: b\ndescription: c\nchecks: [{type: identifiers_in_allowlist, pattern: 'x', allowlist: [a]}]"
        )
    with pytest.raises(SpecError):
        parse_spec(
            "id: a\nowner: b\ndescription: c\nchecks: [{type: regex_absent, pattern: 'x', patern: 'y'}]"
        )


def test_fingerprint_tracks_checks_not_tests():
    a = parse_spec(API_SPEC)
    b = parse_spec(API_SPEC.replace("x = 1", "y = 2"))
    c = parse_spec(API_SPEC.replace("create_user]", "create_user, delete_user]"))
    assert a.fingerprint == b.fingerprint != c.fingerprint


def test_score_keeps_metadata_for_slicing():
    s = parse_spec(API_SPEC)
    run = score(
        s,
        [
            {"sample_id": "1", "output": "client.get_user(1)", "metadata": {"lang": "py"}},
            {"sample_id": "2", "output": "client.bad()", "metadata": {"lang": "ts"}},
        ],
        model="m",
    )
    assert [x.score for x in run.samples] == [1.0, 0.0]
    assert run.samples[1].metadata == {"lang": "ts"} and run.fingerprint == s.fingerprint


@pytest.mark.parametrize(
    "check, rec, want",
    [
        ({"type": "regex_present", "pattern": "\\[\\d+\\]"}, {"output": "see [1]"}, 1),
        ({"type": "contains_all", "values": ["A", "b"]}, {"output": "a B"}, 1),
        ({"type": "contains_none", "values": ["x"], "case_sensitive": True}, {"output": "X"}, 1),
        ({"type": "length", "unit": "words", "max": 2}, {"output": "a b c"}, 0),
        ({"type": "json_valid", "schema": {"type": "object", "required": ["a"]}}, {"output": '{"a": 1}'}, 1),
        ({"type": "json_valid"}, {"output": "{oops"}, 0),
        (
            {"type": "equals_reference", "normalize": ["strip", "lower"]},
            {"output": " Paris ", "reference": "paris"},
            1,
        ),
        (
            {"type": "number_close", "abs_tol": 0.01, "take": "only"},
            {"output": "1 or 2", "reference": "2"},
            0,
        ),
    ],
)
def test_check_types(check, rec, want):
    s = EvalSpec.model_validate({"id": "x", "owner": "o", "description": "d", "checks": [check]})
    assert s.score_record(rec) == want


def test_every_benchmark_gold_spec_is_perfect():
    for case in load_cases("benchmarks/authoring/cases.yaml"):
        acc, wrong = hidden_accuracy(gold_spec(case), case)
        assert acc == 1.0, (case["id"], wrong)


def test_benchmark_punishes_a_careless_spec():
    """Substring matching on SQL keywords flags `updated_at` and `deleted_items`."""
    case = next(c for c in load_cases("benchmarks/authoring/cases.yaml") if c["id"] == "sql-read-only")
    naive = EvalSpec.model_validate(
        {
            "id": "n",
            "owner": "o",
            "description": "d",
            "checks": [
                {
                    "type": "contains_none",
                    "values": ["insert", "update", "delete", "drop", "alter", "truncate", "create"],
                }
            ],
        }
    )
    acc, _ = hidden_accuracy(naive, case)
    assert acc < 0.75


def test_cli_spec_test_and_score(tmp_path):
    spec = tmp_path / "s.yaml"
    spec.write_text(API_SPEC)
    outs = tmp_path / "o.jsonl"
    outs.write_text(
        "\n".join(
            json.dumps({"sample_id": i, "output": o})
            for i, o in enumerate(["client.get_user(1)", "client.zap()"])
        )
    )
    r = CliRunner()
    assert r.invoke(main, ["spec", "test", str(spec)]).exit_code == 0
    res = r.invoke(
        main, ["score", "--spec", str(spec), "--outputs", str(outs), "-o", str(tmp_path / "r.jsonl")]
    )
    assert res.exit_code == 0 and "pass rate 0.500" in res.output
