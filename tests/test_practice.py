"""Exercise the same fictional strategy decisions under two fill assumptions."""
import json
import os
import stat
from pathlib import Path

import pytest

from kalshi_toolbox.cli import build_parser
from kalshi_toolbox.sim import commands
from tests.test_strategy_review import payload


def run(capsys, *args, code=0):
    parsed = build_parser().parse_args(["practice", "--json", *map(str, args)])
    with pytest.raises(SystemExit) as done:
        parsed.func(parsed)
    assert done.value.code == code
    capture = capsys.readouterr()
    assert "PRIVATE" not in capture.out + capture.err
    return json.loads(capture.out)


def test_generated_books_require_no_exchange_or_outcome_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("synthetic data touched an external source")

    from kalshi_toolbox.data import corpus, outcomes
    from kalshi_toolbox.clients.kalshi_client import KalshiClient

    monkeypatch.setattr(commands, "_fetch", forbidden)
    monkeypatch.setattr(KalshiClient, "__init__", forbidden)
    monkeypatch.setattr(corpus, "corpus_files", forbidden)
    monkeypatch.setattr(outcomes, "load_outcomes", forbidden)
    monkeypatch.setattr(outcomes, "save_outcomes", forbidden)
    result = run(capsys, "--html")
    assert result["source"] == "synthetic" and result["seed"] == 6
    full, shown = result["unlimited"], result["displayed"]
    assert full["settled_contracts"] > shown["settled_contracts"] > 0
    assert shown["depth_limited"] > 0 and not shown["depth_missing"]
    assert full["brier_gain"] == shown["brier_gain"] == 0
    assert result["pnl_change"] == round(shown["closed_pnl"] - full["closed_pnl"], 2)
    assert run(capsys) == result
    assert run(capsys, "--seed", 10) != result
    report = Path("data/reports/practice.html")
    lock = report.with_suffix(".html.lock")
    assert {p for p in tmp_path.rglob("*") if p.is_file()} == {report.resolve(), lock.resolve()}
    assert lock.read_bytes() == b""
    assert payload(report.read_text())["practice"] == 1
    assert "offline-review-v1:practice" in report.read_text()
    if os.name == "posix":
        assert stat.S_IMODE(report.stat().st_mode) == 0o600
        assert stat.S_IMODE(lock.stat().st_mode) == 0o600


def test_starter_runs_with_no_project_import_and_is_never_overwritten(tmp_path, capsys):
    path = tmp_path / "PRIVATE.py"
    starter = run(capsys, "--starter", path)
    source = path.read_text()
    assert "def decide(market" in source and "import kalshi_toolbox" not in source
    assert run(capsys, "--strategy", path) == starter
    assert not (tmp_path / "__pycache__").exists()
    path.write_text("private prior work")
    assert run(capsys, "--starter", path, code=1)["error"] == "starter"
    assert path.read_text() == "private prior work"


def test_strategy_receives_one_clean_copy_for_both_replays(tmp_path, monkeypatch, capsys):
    from kalshi_toolbox.sim.synthetic import demo_days

    days, _ = demo_days(seed=2)
    expected = [(t, r["ticker"]) for t, rows in days for r in rows]
    seen = []

    def decide(market):
        from datetime import datetime

        seen.append((datetime.fromisoformat(market["ts"]), market["ticker"]))
        assert all(
            field not in market
            for field in (
                "model_prob",
                "p",
                "result",
                "settlement_ts",
                "yes_value",
                "_replay_decision",
            )
        )
        assert "yes_bid_size_fp" in market and "yes_ask_size_fp" in market
        market["yes_ask"] = 0.01
        return {"side": "yes", "count": 1, "est_prob": 0.01, "rationale": "PRIVATE note"}

    monkeypatch.setattr(commands, "load_decide", lambda _: decide)
    report = tmp_path / "view.html"
    result = run(capsys, "--seed", 2, "--strategy", "PRIVATE.py", "--html", report)
    assert seen == expected
    for mode in ("unlimited", "displayed"):
        assert result[mode]["avg_price"] > 0.01
    assert "PRIVATE" not in report.read_text()
    assert "DEMO-" not in report.read_text()
    assert "trades" not in result and "open" not in result


def test_empty_strategy_produces_zero_fills_and_no_verdict(tmp_path, capsys):
    path = tmp_path / "pass.py"
    path.write_text("def decide(market): return None\n")
    report = run(capsys, "--strategy", path)
    for mode in ("unlimited", "displayed"):
        assert report[mode]["fills"] == 0
        assert report[mode]["brier_gain"] is None


@pytest.mark.parametrize(
    "body",
    [
        "return {}",
        "raise ValueError('PRIVATE data')",
        "raise SystemExit('PRIVATE')",
        "return {'side':'no','count':-1,'est_prob':0.6}",
        "return {'side':'yes','count':10,'est_prob':True}",
    ],
)
def test_bad_script_stops_before_report_and_does_not_echo_text(tmp_path, capsys, body):
    user = tmp_path / "PRIVATE.py"
    user.write_text("print('PRIVATE prompt')\ndef decide(market): " + body + "\n")
    report = tmp_path / "out.html"
    result = run(capsys, "--strategy", user, "--html", report, code=1)
    assert result["error"] == "strategy" and not report.exists()


def test_malformed_seed_never_writes_starter(tmp_path, capsys):
    script = tmp_path / "start.py"
    assert run(capsys, "--seed", -1, "--starter", script, code=1)["error"] == "seed"
    assert not script.exists()


def test_invalid_strategy_never_substitutes_built_in_example(capsys):
    assert run(capsys, "--strategy", "", code=1)["error"] == "strategy"


def test_practice_will_not_replace_an_offline_demo(tmp_path, capsys):
    path = tmp_path / "demo.html"
    commands.run_demo(days=3, html=str(path), quiet=True, out=lambda _: None)
    original = path.read_bytes()
    assert run(capsys, "--html", path, code=1)["error"] == "report"
    assert path.read_bytes() == original


def test_reload_sees_same_size_edit_with_unchanged_mtime(tmp_path):
    path = tmp_path / "same.py"
    path.write_text("def decide(market): return 1\n")
    stamp = path.stat().st_mtime_ns
    assert commands.load_decide(str(path))({}) == 1
    path.write_text("def decide(market): return 2\n")
    os.utime(path, ns=(stamp, stamp))
    assert commands.load_decide(str(path))({}) == 2
