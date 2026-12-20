"""Drive a real parser and a local fixed clock. No exchange or model needed."""

from datetime import datetime, timezone
import json
import sys

import pytest

from kalshi_toolbox.paper import __main__ as cli
from kalshi_toolbox.paper import forward


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    ticker = "EXAMPLE-PRIVATE"
    book = {
        "ticker": ticker, "event_ticker": "EXAMPLE", "captured_at": "2032-01-01T01:00:00Z",
        "close_time": "2032-01-01T02:00:00Z",
        "orderbook_fp": {"yes_dollars": [["0.37", "1.00"]], "no_dollars": [["0.60", "3.00"]]},
    }
    def write(name, row):
        (tmp_path / name).write_text(json.dumps(row) + "\n")

    write("book", book)
    write("result", {"ticker": ticker, "settlement_ts": "2032-01-01T02:05:00Z", "result": "yes"})

    def invoke(*args, hour=1, error=False):
        monkeypatch.setattr(sys, "argv", ["paper", *args])
        monkeypatch.setattr(forward, "_clock", lambda _: datetime(2032, 1, 1, hour, 2, tzinfo=timezone.utc))
        if error:
            with pytest.raises(SystemExit) as exc:
                cli.main()
            assert exc.value.code == 2
        else:
            cli.main()
        out, err = capsys.readouterr()
        assert ticker not in out + err and str(tmp_path) not in out + err
        if error:
            assert out == ""
            return err
        return json.loads(out) if "--json" in args else out

    return invoke


def test_commit_and_score_cli(run, tmp_path):
    frozen = run("--books", "book", "--freeze", "frozen", "--json")
    assert frozen["markets"] == 1 and frozen["source"] == "local"
    (tmp_path / "book").rename(tmp_path / "archived-book")
    args = ["--score", "frozen", "--sha256", frozen["sha256"]]
    assert "pending" in run(*args)
    assert "future" in run(*args, "--outcomes", "result", error=True)
    text = run(*args, "--outcomes", "result", hour=3)
    assert "174¢" in text and "+2¢" in text
    scores = run(*args, "--outcomes", "result", "--json", hour=3)
    assert scores["scenarios"][0]["A"]["net_cents"] == 174
    assert scores["receipt_sha256"] == frozen["sha256"]


def test_new_file_and_digest_required(run, tmp_path):
    out = run("--books", "book", "--freeze", "frozen")
    assert "SHA-256" in out and "profit" not in out
    original = (tmp_path / "frozen").read_bytes()
    run("--books", "book", "--freeze", "frozen", error=True)
    run("--score", "frozen", "--outcomes", "result", hour=3, error=True)
    run("--score", "frozen", "--sha256", "a" * 64, error=True)
    assert (tmp_path / "frozen").read_bytes() == original


@pytest.mark.parametrize("args", [
    ["--demo", "--freeze", "frozen"],
    ["--books", "book", "--freeze", "frozen", "--outcomes", "result"],
    ["--books", "book", "--freeze", "frozen", "--holdout-pct", "10"],
    ["--books", "book", "--freeze", "frozen", "--explain"],
    ["--books", "book", "--freeze", "frozen", "--decisions", "--json"],
    ["--books", "book", "--sha256", "a" * 64],
])
def test_freeze_does_not_accept_a_scored_run(run, tmp_path, args):
    run(*args, error=True)
    assert not (tmp_path / "frozen").exists()


@pytest.mark.parametrize("args", [
    ["--cash-cents", "100000"], ["--rule", "book"], ["--compare", "book"],
    ["--compare-forecasts", "book"], ["--sample", "2"], ["--freeze", "frozen"],
    ["--holdout-from", "2031-01-01T00:00:00Z"], ["--explain"], ["--decisions"],
])
def test_score_does_not_accept_new_inputs(run, args):
    saved = run("--books", "book", "--freeze", "frozen", "--json")
    run("--score", "frozen", "--sha256", saved["sha256"], *args, error=True)
