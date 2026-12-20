"""The local study runner must read data, never strategy code or account settings."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from kalshi_toolbox.workbench import Rule

ROOT = Path(__file__).resolve().parents[1]
BOOK = {
    "ticker": "SIM-X",
    "event_ticker": "SIM",
    "captured_at": "2031-03-01T01:00:00Z",
    "close_time": "2031-03-01T02:00:00Z",
    "orderbook_fp": {"yes_dollars": [["0.3700", "3.05"]], "no_dollars": [["0.6000", "5.00"]]},
}
OUTCOME = {"ticker": "SIM-X", "settlement_ts": "2031-03-01T02:10:00Z", "result": "yes"}
PREDICTION = {"ticker": "SIM-X", "as_of": "2031-03-01T00:59:00Z", "yes_pct": 70}


def invoke(*args, success=True):
    # No site packages, shell, inherited credentials or per-user Python config.
    cmd = [sys.executable, "-SB", "-m", "kalshi_toolbox.paper", *map(str, args)]
    result = subprocess.run(
        cmd, text=True, capture_output=True, cwd=ROOT, env={"PATH": os.defpath}, timeout=10
    )
    assert result.returncode == (0 if success else 2), result.stderr
    if not success:
        assert not result.stdout
        assert "Traceback" not in result.stderr
        return result.stderr
    assert result.stderr == ""
    return json.loads(result.stdout) if "--json" in args else result.stdout


def file(tmp_path, obj, name="example.json"):
    path = tmp_path / name
    path.write_text(json.dumps(obj) + "\n", encoding="utf-8")
    return path


def plan(**updates):
    return {"format": "kalshibot.rule.v1", "sample": 1, "rule": {**asdict(Rule("yes")), **updates}}


def test_cli_comparison_uses_same_quotes_and_matches_the_download(tmp_path):
    other = file(tmp_path, plan(method="forecast", cost=1))
    result = invoke("--demo", "--compare", other, "--json")
    assert result["source"] == "fictional"
    assert result["sample"] == 1
    assert result["summary"]["net_cents"] == -111
    assert result["comparison"]["net_cents"] == -171
    assert result["net_difference_cents"] == 60
    assert "rows" not in result
    assert "Fictional" in invoke("--demo")


def test_user_snapshots_with_separate_forecasts_and_outcomes(tmp_path):
    rule = file(tmp_path, plan(method="forecast", cost=2))
    args = [
        "--rule",
        rule,
        "--books",
        file(tmp_path, BOOK, "books.jsonl"),
        "--forecasts",
        file(tmp_path, PREDICTION, "forecasts.jsonl"),
    ]
    private = invoke(*args, "--json")
    assert "SIM-X" not in json.dumps(private)
    assert private["summary"]["net_cents"] is None
    assert private["summary"]["open_at_cost_cents"] == 209
    assert "withheld" in invoke(*args)
    full = invoke(
        *args, "--outcomes", file(tmp_path, OUTCOME, "outcomes.jsonl"), "--json", "--decisions"
    )
    assert full["summary"]["net_cents"] == 289
    assert full["rows"][0]["ticker"] == "SIM-X"
    assert full["rows"][0]["reason"] == "filled"
    assert full["summary"]["adjusted_books"] == 1
    assert full["source"] == "local"


def test_unavailable_or_subcent_prices_are_not_silent_drops(tmp_path):
    one = {**BOOK, "orderbook_fp": {**BOOK["orderbook_fp"], "no_dollars": []}}
    path = file(tmp_path, one)
    out = invoke("--books", path, "--json")
    assert out["summary"]["reasons"] == {"unavailable": 1}
    assert "unavailable" in invoke("--books", path)


@pytest.mark.parametrize(
    "change",
    [
        {"ticker": "../../account"},
        {"captured_at": "2030-03-05"},
        {"captured_at": "2031-03-01T01:00:00+00:60"},
        {"close_time": "2031-03-01T02:00:00-03:75"},
        {"captured_at": "0001-01-01T00:00:00+01:00"},
        {"close_time": "9999-12-31T23:59:59-01:00"},
        {"close_time": "bad"},
        {"outcome": "yes"},
        {"orderbook_fp": None},
        {"_meta": "hidden-private-marker"},
    ],
)
def test_invalid_books_fail_without_echoing_private_inputs(tmp_path, change):
    path = file(tmp_path, {**BOOK, **change}, "hidden-private-marker.json")
    err = invoke("--books", path, success=False)
    assert "hidden-private-marker" not in err and "SIM-X" not in err and "row 1" in err


@pytest.mark.parametrize(
    "bad",
    [
        '{"format":"a","format":"b"}',
        '{"method":NaN}',
        "import sys",
        "[]",
        json.dumps(plan(method="live")),
        json.dumps(plan(limit=0)),
        json.dumps(plan(size=True)),
        json.dumps({**plan(), "account": "hidden-private-marker"}),
    ],
)
def test_no_code_loading_and_no_ambiguous_or_unrecognized_options(tmp_path, bad):
    path = tmp_path / "hidden-private-marker"
    path.write_text(bad)
    err = invoke("--demo", "--rule", path, success=False)
    assert "hidden-private-marker" not in err


def test_data_sources_are_explicit_and_configuration_is_consistent(tmp_path):
    invoke(success=False)
    invoke("--demo", "--books", "file", success=False)
    invoke("--demo", "--forecasts", "file", success=False)
    invoke("--demo", "--decisions", success=False)
    invoke("--books", "nothing", success=False)
    invoke("--demo", "--cash-cents", "0", success=False)
    other = file(tmp_path, {**plan(method="no"), "sample": 2})
    invoke("--demo", "--compare", other, success=False)
    assert invoke("--demo", "--compare", other, "--sample", "4", "--json")["sample"] == 4


def test_documented_example_can_be_run_directly(tmp_path):
    import re

    text = (ROOT / "docs/PAPER_STUDY.md").read_text(encoding="utf-8")
    names = ["forecast.json", "books.jsonl", "forecasts.jsonl", "outcomes.jsonl"]
    snippets = re.findall(r"```json\n(.*?)\n```", text, re.S)
    for name, snippet in zip(names, snippets, strict=True):
        (tmp_path / name).write_text(snippet, encoding="utf-8")
    result = invoke(
        "--rule",
        tmp_path / names[0],
        "--books",
        tmp_path / names[1],
        "--forecasts",
        tmp_path / names[2],
        "--outcomes",
        tmp_path / names[3],
        "--cash-cents",
        1000,
        "--order-cents",
        300,
        "--event-cents",
        400,
    )
    assert "1 trade in 1 event · net 290¢" in result

    attempts, = re.findall(r"```jsonl\n(.*?)\n```", text, re.S)
    log = tmp_path / "requests.jsonl"
    log.write_text(attempts, encoding="utf-8")
    report = invoke(
        "--rule", tmp_path / names[0], "--books", tmp_path / names[1],
        "--requests", log, "--outcomes", tmp_path / names[3], "--json",
    )
    assert report["summary"]["unanswered_requests"] == 1
    assert report["summary"]["net_microusd"] == 2_902_000


def test_invalid_boundary_offset_cannot_silently_change_the_test_window():
    stamp = "2030-01-02T05:00:00+00:60"
    error = invoke("--demo", "--holdout-from", stamp, success=False)
    assert "timestamp" in error and stamp not in error


def test_equivalent_utc_offsets_define_the_same_boundary():
    def split(stamp):
        return invoke("--demo", "--holdout-from", stamp, "--json")

    assert split("2030-01-02T05:00:00+05:30") == split("2030-01-01T23:30:00Z")
