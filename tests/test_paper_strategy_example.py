"""Example 05 uses only a fictional book or the anonymous snapshot API."""

from datetime import datetime, timedelta, timezone
from importlib import import_module
import re

import pytest

from kalshi_toolbox.paper import capture, forward
from kalshi_toolbox.paper.books import Top
from kalshi_toolbox.paper.study import Outcome, Snapshot

example = import_module("examples.05_paper_strategy")


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PAPER_TRADING_DB", str(tmp_path / "unused.db"))
    monkeypatch.setattr(capture, "_get", lambda _: pytest.fail("unexpected network"))


def test_boundary_fill_debit_outcomes_and_no_side(capsys, tmp_path):
    example.main(["--demo"])
    text = capsys.readouterr().out
    assert "Fictional" in text and "YES 40¢ × 3" in text and "NO 62¢ × 7" in text
    assert "Paper YES · 3 of 10 at 40¢" in text
    assert "fee 6¢" in text and "debit 126¢" in text
    assert "YES +174¢" in text and "NO -126¢" in text
    assert "expected +9¢" in text and "required 9¢" in text

    example.main(["--demo", "--prob", ".44"])
    text = capsys.readouterr().out
    assert "Skip" in text and "expected +6¢" in text and "required 9¢" in text
    assert "debit" not in text
    example.main(["--demo", "--prob", "0.300", "--count", "2"])
    text = capsys.readouterr().out
    assert "Paper NO · 2 of 2 at 62¢" in text and "fee 4¢" in text
    assert "YES -128¢" in text and "NO +72¢" in text
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("args", [
    [], ["ABC"], ["--demo", "ABC"], ["--demo", "--freeze", "out"],
    ["--demo", "--pro", ".40"], ["ABC?x", "--prob", ".5"],
    *[["ABC", "--prob", val] for val in ("-0.1", "1.01", "NaN", "inf", "0.451", "2e-1")],
    *[["ABC", "--prob", "0.5", opt, val] for opt, val in (
        ("--count", "0"), ("--count", "21"), ("--min-edge", "0"),
        ("--min-edge", ".021"), ("--min-edge", ".21"), ("--max-price", "100"),
    )],
])
def test_invalid_before_io(args, capsys, tmp_path):
    with pytest.raises(SystemExit) as err:
        example.main(args)
    assert err.value.code == 2 and not capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_private_receipt_agrees_with_preview_and_score(monkeypatch, tmp_path, capsys):
    start = datetime.now(timezone.utc)
    close = start + timedelta(hours=1)

    def observe(ticker):
        # Buying at a native 39.01¢ would cost 40¢ in the study. Discard partial depth.
        return Snapshot(ticker, "EVENT", datetime.now(timezone.utc), close, Top(3901, 6300, 398, 700))
    monkeypatch.setattr(capture, "read_snapshot", observe)
    args = ["ABC", "--prob", ".45", "--max-price", "40"]
    example.main(args)
    assert "3 of 10 at 40¢" in capsys.readouterr().out and not list(tmp_path.iterdir())
    path = tmp_path / "private.json"
    example.main([*args, "--freeze", str(path)])
    text = capsys.readouterr().out
    assert "debit 126¢" in text and str(path) not in text
    digest = re.search(r"[a-f0-9]{64}", text)[0]
    data = path.read_bytes()
    assert forward.score(path, digest, [])["missing"] == 1
    monkeypatch.setattr(forward, "_clock", lambda _: close)
    result = forward.score(path, digest, [Outcome("ABC", close, True)])
    assert [row["A"]["net_cents"] for row in result["scenarios"]] == [174, 0, 0]
    with pytest.raises(SystemExit):
        example.main([*args, "--freeze", str(path)])
    assert path.read_bytes() == data and not capsys.readouterr().out


def test_explain_skips(monkeypatch, capsys):
    example.main(["--demo", "--max-price", "39"])
    assert "Skip" in (out := capsys.readouterr().out) and "39¢" in out

    def observe(ticker):
        now = datetime.now(timezone.utc)
        return Snapshot(ticker, "EVENT", now, now + timedelta(hours=1), None,
                        book_issue="missing_no_bids")

    monkeypatch.setattr(capture, "read_snapshot", observe)
    example.main(["ABC", "--prob", "1"])
    assert "missing NO bids" in capsys.readouterr().out


@pytest.mark.parametrize("age,reason", [(0, "no whole contract"), (301, "stale")])
def test_no_paper_fill_with_fractional_depth_or_old_answer(age, reason, monkeypatch, capsys):
    def observe(ticker):
        now = datetime.now(timezone.utc) + timedelta(seconds=age)
        return Snapshot(ticker, "EVENT", now, now + timedelta(hours=1), Top(4000, 6200, 99, 700))

    monkeypatch.setattr(capture, "read_snapshot", observe)
    example.main(["ABC", "--prob", "1"])
    out = capsys.readouterr().out
    assert "Skip" in out and reason in out and "debit" not in out
