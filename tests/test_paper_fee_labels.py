"""Distinguish stored gross P&L from a one-contract trading fee estimate.

No network, no .env, no KalshiClient: the DB is a tmp SQLite file.
"""
import pytest

from kalshi_toolbox.paper import runner as paper_trader
from kalshi_toolbox.paper import tracker
from kalshi_toolbox.paper.dashboard import generate_html


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(tracker, "DB_PATH", str(tmp_path / "paper.db"))


def test_empty_dashboard_labels_pnl_as_before_fees():
    html = generate_html()
    assert "Win Rate (before fees)" in html
    assert "Total P&amp;L (before fees)" in html
    assert "Avg Return / Trade (before fees)" in html
    assert "excludes Kalshi trading fees" in html


def test_dashboard_win_rate_label_and_total_after_one_win():
    i = tracker.log_signal("MKT-A", "Title MKT-A", "YES", 0.40, 0.7, "why")
    tracker.settle_signal(i, 1.0)
    html = generate_html()
    assert "Win Rate (before fees)" in html
    assert "$0.60" in html


def test_print_stats_labels_pnl_as_before_fees(capsys):
    paper_trader.print_stats()
    out = capsys.readouterr().out
    assert "Win rate (before fees)" in out
    assert "Total P&L (before fees)" in out
    assert "Avg return (before fees)" in out
    assert "excludes Kalshi trading fees" in out


def test_print_stats_agrees_with_the_report_when_fees_reverse_the_sign(capsys):
    for price, result in [(0.5, 1), (0.49, 0)]:
        i = tracker.log_signal("UNTRUSTED", "PRIVATE", "YES", price, 0.7, "SENSITIVE")
        tracker.settle_signal(i, result)
    paper_trader.print_stats()
    out = capsys.readouterr().out
    assert "$0.01" in out and "$0.04" in out and "−$0.03" in out
    assert all(key not in out for key in ("UNTRUSTED", "PRIVATE", "SENSITIVE"))
    assert "−$0.03" in generate_html()
