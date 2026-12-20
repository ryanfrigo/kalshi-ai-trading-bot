"""Only complete hypothetical one-unit records may support a summary."""

from contextlib import closing
from decimal import Context, ROUND_UP, localcontext
from html import unescape

import pytest

from kalshi_toolbox.paper import dashboard, runner, tracker
from kalshi_toolbox.paper.review import read_report


@pytest.fixture
def paper(tmp_path, monkeypatch):
    path = tmp_path / "fiction.db"
    monkeypatch.setattr(tracker, "DB_PATH", str(path))
    return path


def log(number, price=0.48, side="YES"):
    return tracker.log_signal(f"DEMO-{number}", "Fictional title", side, price, 0.6, "private-note")


def update(signal, clause):
    with closing(tracker.get_connection()) as db, db:
        db.execute("UPDATE signals SET " + clause + " WHERE id=?", (signal,))


@pytest.mark.parametrize(
    "clause",
    [
        "pnl=NULL",
        "pnl=0.48",
        "pnl=-0.4799",
        "pnl=-0.48001",
        "pnl='invalid'",
        "side='NO'",
        "side='other'",
        "side='yes'",
        "entry_price=1",
        "entry_price=0.33",
        "strategy=x'00'",
        "reasoning=x'00'",
        "confidence=93",
        "confidence=-0.1",
        "confidence='wrong'",
        "outcome=NULL",
        "outcome='win'",
        "outcome='pending'",
        "outcome='void'",
        "outcome='unknown'",
        "settlement_price=0.21",
        "settlement_price=NULL",
        "settlement_price=2",
        "settled_at=NULL",
        "settled_at='2020-01-01T00:00:00Z'",
        "settled_at='2999-01-01T00:00:00Z'",
        "timestamp='2020-03-03'",
        "timestamp='2021-02-01X12:00:00Z'",
        "settled_at='yesterday'",
    ],
)
async def test_missing_or_changed_loss_never_leaves_an_apparent_gain(paper, clause, capsys):
    winner, loser = log(1), log(2)
    tracker.settle_signal(winner, 1)
    tracker.settle_signal(loser, 0)
    target = dashboard.dashboard_path()
    original = dashboard.generate_html(str(target))
    assert "$0.04" in original
    update(loser, clause)
    before = paper.read_bytes()
    for flag in ("--stats", "--dashboard"):
        assert await runner.main([flag]) == 1
        result = capsys.readouterr()
        assert not result.out and "paper" in result.err.lower()
        assert not any(
            x in result.err for x in ("$", "private-note", "Fictional", "DEMO-", str(paper))
        )
        assert target.read_text() == original
        assert paper.read_bytes() == before


@pytest.mark.parametrize("clause", ["pnl=0", "settled_at=timestamp", "settlement_price=0.4"])
def test_pending_with_prices_or_credit_cannot_appear_in_a_report(paper, clause):
    update(log(1), clause)
    with pytest.raises(ValueError):
        dashboard.generate_html()


@pytest.mark.parametrize("clause", ["pnl=0.2", "settlement_price=0", "outcome='push'"])
def test_void_must_be_an_explicit_refund_without_a_payout(paper, clause):
    signal = log(1)
    tracker.settle_signal(signal, None, void=True)
    update(signal, clause)
    with pytest.raises(ValueError):
        dashboard.generate_html()


def test_subcent_gross_and_net_survive_the_page_and_terminal(paper, capsys):
    tracker.settle_signal(log(1, 0.4001), 0.42)
    runner.print_stats()
    console = capsys.readouterr().out
    page = unescape(dashboard.generate_html())
    for text in (console, page):
        assert "$0.0199" in text
        assert "−$0.0001" in text or "-$0.0001" in text or "$-0.0001" in text


def test_offsets_keep_the_same_totals_and_chronology(paper):
    for number in (1, 2):
        signal = log(number)
        tracker.settle_signal(signal, 1 if number == 1 else 0)
        update(signal, "timestamp='2025-12-31T12:00:00Z'")
    update(1, "settled_at='2026-01-01T00:00:00-07:00'")
    update(2, "settled_at='2026-01-01T06:00:00Z'")
    series = dashboard._series(tracker.get_all_signals())
    assert series[1] == pytest.approx((-0.48, -0.5))
    assert series[2] == pytest.approx((0.04, 0.0))


def test_binary_scalar_void_and_pending_records_still_render_in_a_hostile_decimal_context(paper):
    tracker.settle_signal(log(1), 0)
    tracker.settle_signal(log(2, 0.3333333333333333, "NO"), 0)
    tracker.settle_signal(log(3, 0.30, "NO"), 0.70)
    tracker.settle_signal(log(4), None, void=True)
    log(5)
    with localcontext(Context(prec=2, rounding=ROUND_UP)):
        html = dashboard.generate_html()
        assert html.count("Fictional title") == 5


@pytest.mark.parametrize(
    "field,bad",
    [
        ("estimated_fee", 0.0),
        ("estimated_fee", True),
        ("estimated_net_pnl", -0.48),
        ("estimated_net_pnl", None),
        ("pnl", True),
        ("id", False),
        ("entry_price", float("inf")),
    ],
)
def test_a_summary_cannot_certify_altered_derived_amounts(paper, monkeypatch, field, bad):
    tracker.settle_signal(log(1), 0)
    rows = tracker.get_all_signals()
    rows[0][field] = bad
    monkeypatch.setattr(tracker, "get_all_signals", lambda: rows)
    with pytest.raises(ValueError):
        runner.print_stats()


def test_duplicate_ids_cannot_enter_a_summary(paper, monkeypatch):
    tracker.settle_signal(log(1), 0)
    rows = tracker.get_all_signals()
    monkeypatch.setattr(tracker, "get_all_signals", lambda: rows * 2)
    with pytest.raises(ValueError):
        runner.print_stats()


def test_offsets_change_entry_order_and_utc_date_without_mutating_input(paper, monkeypatch):
    earlier, later = log(1), log(2)
    update(earlier, "timestamp='2026-01-02T01:30:00+10:00'")
    update(later, "timestamp='2026-01-01T22:30:00Z'")
    original = tracker.get_all_signals()
    monkeypatch.setattr(tracker, "get_all_signals", lambda: original)
    rows, _ = read_report()
    assert [r["id"] for r in rows] == [later, earlier]
    assert [r["id"] for r in original] == [earlier, later]
    html = dashboard.generate_html()
    assert html.index("2026-01-01 22:30") < html.index("2026-01-01 15:30")


def test_only_one_sqlite_snapshot_supplies_totals_and_rows(paper, monkeypatch):
    tracker.settle_signal(log(1, 0.5001), 1)
    tracker.settle_signal(log(2, 0.4998), 0)
    records = tracker.get_all_signals()
    once = iter([records])
    monkeypatch.setattr(tracker, "get_all_signals", lambda: next(once))
    page = dashboard.generate_html()
    assert "$0.0001" in page and "−$0.0399" in page
    assert page.count("Fictional title") == 2
