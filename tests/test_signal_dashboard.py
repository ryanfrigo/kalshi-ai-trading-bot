"""Only simulated, synthetic paper rows. Never read an operator's local database."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from kalshi_toolbox.paper import dashboard, tracker


@pytest.fixture(autouse=True)
def empty(tmp_path, monkeypatch):
    monkeypatch.setattr(tracker, "DB_PATH", str(tmp_path / "signals.db"))


def new(price=0.45, **updates):
    fields = {
        "market_id": "FICTIONAL-ONLY", "market_title": "Fictional",
        "side": "YES", "entry_price": price, "confidence": 0.61,
        "reasoning": "a private note", "strategy": "a private rule",
    }
    return tracker.log_signal(**{**fields, **updates})


def change(signal, **fields):
    with tracker.get_connection() as conn:
        assignments = ", ".join(key + "=?" for key in fields)
        conn.execute("UPDATE signals SET " + assignments + " WHERE id=?", [*fields.values(), signal])
    conn.close()


def test_no_market_text_identifiers_notes_or_executable_content(tmp_path):
    secret = "UNTRUSTED-MARKET-STRING"
    signal = new(market_id=secret, market_title=secret, strategy=secret, reasoning=secret)
    tracker.settle_signal(signal, 1)
    path = tmp_path / "report.html"
    html = dashboard.generate_html(path)
    assert path.read_text() == html
    assert secret not in html
    assert "<script" not in html.lower() and "https://" not in html
    assert "default-src 'none'" in html and "form-action 'none'" in html
    assert "<svg" in html and "Signal #" in html
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0


def test_costs_can_reverse_a_positive_gross_result_and_pending_stays_separate():
    tracker.settle_signal(new(0.49), 1)
    tracker.settle_signal(new(0.50), 0)
    new(0.71)
    html = dashboard.generate_html()
    assert "$0.01" in html and "$0.04" in html and "−$0.03" in html
    assert "1 pending" in html
    assert "excludes Kalshi trading fees" in html
    assert "model charges" in html


def test_missing_or_sub_cent_value_never_silently_books_free_execution():
    tracker.settle_signal(new(0.335), 1)
    html = dashboard.generate_html()
    assert "Fee estimate unavailable" in html
    assert "$0.6650" in html
    assert "data-series=\"estimate\"" not in html


@pytest.mark.parametrize("update", [
    {"pnl": None}, {"outcome": "unknown"}, {"settled_at": "unreadable"},
    {"pnl": -0.5}, {"settlement_price": 0.5}, {"side": "unknown"},
    {"entry_price": -0.1}, {"settled_at": "2000-01-01T00:00:00Z"},
    {"outcome": "pending"},
])
def test_bad_ledger_withholds_performance(update):
    i = new()
    tracker.settle_signal(i, 1)
    change(i, **update)
    html = dashboard.generate_html()
    assert "Results withheld" in html
    assert "$0.55" not in html and "data-series=" not in html
    assert "a private note" not in html


def test_chronology_uses_posted_times_and_groups_ties():
    a, b, c = new(0.80), new(0.50), new(0.40)
    tracker.settle_signal(a, 1)
    tracker.settle_signal(b, 1)
    tracker.settle_signal(c, 0)
    for i in (a, b, c):
        change(i, timestamp="2024-02-10T01:00:00Z")
    change(a, settled_at="2024-02-13T13:00:00Z")
    change(b, settled_at="2024-02-12T10:00:00Z")
    change(c, settled_at="2024-02-12T09:00:00-01:00")
    view = dashboard.summarize(tracker.get_all_signals())
    assert view.gross == [0, 1000, 3000]
    assert view.estimate == [0, 600, 2400]


def test_void_refund_has_no_fictional_entry_charge():
    tracker.settle_signal(new(0.55), None, void=True)
    view = dashboard.summarize(tracker.get_all_signals())
    assert view.gross == view.estimate == [0, 0]


def test_demo_works_from_checkout_without_packages_settings_or_database(tmp_path):
    target = tmp_path / "example.html"
    run = subprocess.run(
        [sys.executable, "-SB", "-m", "kalshi_toolbox.paper.dashboard",
         "--demo", "--output", str(target)],
        env={"PAPER_TRADING_DB": str(tmp_path / "must-not-exist.db")},
        cwd=Path(__file__).resolve().parents[1], capture_output=True, check=False,
    )
    assert run.returncode == 0
    assert target.is_file() and "Fictional" in target.read_text()
    assert not (tmp_path / "must-not-exist.db").exists()


def test_output_cannot_replace_ledger_or_other_file(tmp_path):
    i = new()
    db = Path(tracker.DB_PATH)
    protected = tmp_path / "existing.html"
    protected.write_text("saved work")
    for target in (db, protected):
        before = target.read_bytes()
        with pytest.raises((ValueError, FileExistsError)):
            dashboard.generate_html(target)
        assert target.read_bytes() == before
    assert tracker.get_pending_signals()[0]["id"] == i


def test_example_matches_the_single_contract_workbench():
    from kalshi_toolbox.workbench import Rule, demo, replay
    trades = [row for row in replay(demo(5), Rule("forecast", size=1)) if row.filled]
    view = dashboard.summarize(dashboard.example())
    assert len(view.rows) == len(trades) == 24
    assert view.gross[-1] == 100 * sum(row.net + row.fee for row in trades) == 3700
    assert view.estimate[-1] == 100 * sum(row.net for row in trades) == -800
    for row, trade in zip(reversed(view.rows), trades, strict=True):
        assert row.number == trade.market and row.charge == trade.fee * 100
        assert row.gross - row.charge == trade.net * 100


def test_only_generated_reports_can_be_replaced_without_following_links(tmp_path):
    report = tmp_path / "ledger.html"
    dashboard.generate_html(report, fictional=True)
    linked = tmp_path / "attachment.html"
    linked.symlink_to(report)
    before = report.read_bytes()
    with pytest.raises(ValueError):
        dashboard.generate_html(linked)
    assert report.read_bytes() == before
    new()
    dashboard.generate_html(report)
    assert report.read_bytes() != before and "1 pending" in report.read_text()
    assert "Fictional sample" not in report.read_text()


def test_unreported_standalone_balance_is_never_charted():
    new()
    html = dashboard.generate_html()
    assert "1 pending" in html and "data-series=" not in html
    assert "first verified settlement" in html


def run_report(*args):
    return subprocess.run(
        [sys.executable, "-SB", "-m", "kalshi_toolbox.paper.dashboard", *args],
        env={"PAPER_TRADING_DB": str(tracker.DB_PATH)},
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=False,
    )


def test_aggregate_example_is_offline_and_does_not_write(tmp_path):
    out = run_report("--demo", "--json")
    assert out.returncode == 0 and not out.stderr
    data = json.loads(out.stdout)
    assert data["source"] == "fictional" and data["settled"] == 24
    assert (data["gross_pnl"], data["estimated_entry_fees"], data["estimated_net_pnl"]) == (0.37, 0.45, -0.08)
    assert data["unit"] == "USD" and data["contracts_per_signal"] == 1
    assert "model" in data["excluded"]
    cli = run_report("--demo", "--stats")
    assert "−$0.08" in cli.stdout and "Fictional" in cli.stdout
    assert run_report("--stats", "--output", str(tmp_path / "wrong.html")).returncode == 2
    assert not list(tmp_path.iterdir())


def test_invalid_publication_is_withheld_without_echoing_private_data():
    i = new()
    tracker.settle_signal(i, 0)
    out = run_report("--json")
    assert out.returncode == 0 and json.loads(out.stdout)["source"] == "local"
    assert "FICTIONAL-ONLY" not in out.stdout and "private" not in out.stdout
    change(i, pnl=0.95)
    out = run_report("--json")
    assert out.returncode == 2 and not out.stdout
    assert "withheld" in out.stderr and "Traceback" not in out.stderr
    assert "private" not in out.stderr and str(tracker.DB_PATH) not in out.stderr


def test_dashboard_reports_a_broken_database_without_publishing_a_zero(tmp_path):
    Path(tracker.DB_PATH).write_bytes(b"INVALID-PRIVATE-LEDGER")
    out = run_report("--stats")
    assert out.returncode == 2 and not out.stdout
    assert "withheld" in out.stderr and "Traceback" not in out.stderr
    assert "INVALID-PRIVATE" not in out.stderr
