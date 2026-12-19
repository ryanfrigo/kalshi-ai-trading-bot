"""Paper-mode P&L is not net of Kalshi fees, so every user-facing label says so.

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
    assert "$0.58" in html and "Fees $0.02" in html


def test_paper_report_contains_no_remote_code_and_escapes_private_fields(tmp_path):
    text = '<a href="bad">test & "quotes"</a>'
    tracker.log_signal(text, text, "YES", .4, None, text, strategy=text)
    report = tmp_path / "paper.html"
    html = generate_html(str(report))
    assert text not in html
    assert html.count("&lt;a href=&quot;bad&quot;&gt;") == 4
    assert "<script" not in html and "https://" not in html and "default-src 'none'" in html
    assert report.stat().st_mode & 0o777 == 0o600
    assert generate_html(str(report)) == report.read_text()
    report.write_text("Private notes")
    with pytest.raises(ValueError, match="matching"):
        generate_html(str(report))
    assert report.read_text() == "Private notes"


def test_cumulative_results_follow_settlements_instead_of_entry_order():
    from kalshi_toolbox.paper.dashboard import _series

    first, second = [tracker.log_signal(str(i), str(i), "YES", .4, .6, "") for i in range(2)]
    tracker.settle_signal(second, 0)
    tracker.settle_signal(first, 1)
    signals = tracker.get_all_signals()
    for s in signals:
        s["settled_at"] = "2026-01-02" if s["id"] == first else "2026-01-01"
    curve = _series(signals)
    assert curve[1] == pytest.approx((-.4, -.42))
    assert curve[2] == pytest.approx((.2, .16))


def test_print_stats_labels_pnl_as_before_fees(capsys):
    paper_trader.print_stats()
    out = capsys.readouterr().out
    assert "Win rate (before fees)" in out
    assert "Total P&L (before fees)" in out
    assert "Avg return (before fees)" in out
    assert "excludes Kalshi trading fees" in out
    assert "after estimated general taker fees" in out
