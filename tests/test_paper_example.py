"""Fictional dashboard and honest treatment of unsettled simulated positions."""

from decimal import Context, ROUND_DOWN, localcontext
from itertools import product

import pytest

from kalshi_toolbox.paper import dashboard, example, runner, tracker
from kalshi_toolbox.paper.review import read_report, review_rows


@pytest.fixture
def private_db(tmp_path, monkeypatch):
    path = tmp_path / "private.db"
    monkeypatch.setattr(tracker, "DB_PATH", str(path))
    return path


def signal(label="Private", price=0.5):
    return tracker.log_signal(
        "PRIVATE-ID", label, "YES", price, 0.63, "private operator note", strategy="private method"
    )


async def test_example_is_deterministic_and_cannot_reach_an_account_or_the_ledger(
    private_db, monkeypatch, capsys
):
    def blocked(*a, **kw):
        pytest.fail("The example must not open a ledger or contact a service")

    for name in ("get_all_signals", "get_connection", "log_signal", "get_pending_signals"):
        monkeypatch.setattr(tracker, name, blocked)
    monkeypatch.setattr(runner, "PublicMarkets", blocked)
    monkeypatch.setattr(runner, "analyze", blocked)
    target = private_db.with_name("example.html")
    with localcontext(Context(prec=2, rounding=ROUND_DOWN)):
        assert await runner.main(["--example", str(target)]) == 0
    page = target.read_text()
    assert not private_db.exists()
    assert target.stat().st_mode & 0o777 == 0o600
    assert await runner.main(["--example", str(target)]) == 0
    assert page == target.read_text()
    assert not capsys.readouterr().err
    assert "Fictional example" in page and "No real orders" in page
    assert "−$0.08" in page and "$0.06" in page and "Fees $0.14" in page
    assert "−$1.21" in page and "$0.79" in page and "66.7%" in page
    assert page.count("<summary>") >= 10
    assert "<script" not in page and "://" not in page
    assert " href=" not in page and " src=" not in page
    assert "connect-src 'none'" in page
    assert "default-src 'none'" in page and "form-action 'none'" in page
    assert not any(str(x) in page for x in (private_db, "private operator note", "PRIVATE-ID"))


async def test_a_demo_does_not_replace_a_private_file_and_the_reverse(private_db):
    signal()
    target = private_db.with_name("report.html")
    original = dashboard.generate_html(str(target))
    assert "private operator note" in original and "Fictional example" not in original
    assert await runner.main(["--example", str(target)]) == 1
    assert target.read_text() == original
    example = private_db.with_name("demo.html")
    assert await runner.main(["--example", str(example)]) == 0
    data = example.read_bytes()
    with pytest.raises(ValueError, match="matching"):
        dashboard.generate_html(str(example))
    assert example.read_bytes() == data
    assert await runner.main(["--example", str(private_db)]) == 1
    assert len(tracker.get_pending_signals()) == 1


@pytest.mark.parametrize("n", [0, 1, 2, 4])
def test_pending_scenarios_keep_the_checked_net_and_charge_each_unresolved_unit(private_db, n):
    tracker.settle_signal(signal(price=0.59), 1)
    tracker.settle_signal(signal(), None, void=True)
    for price in (0.05, 0.3, 0.7456, 0.93)[:n]:
        signal(price=price)
    before = private_db.read_bytes()
    rows, stats = read_report()
    assert stats["estimated_net_pnl"] == 0.39 and stats["pending"] == n
    assert stats["pushes"] == 0 and stats["voids"] == 1
    unit_costs = [600, 3200, 7656, 9400][:n]
    outcomes = [
        3900 + sum(pay - cost for pay, cost in zip(payouts, unit_costs, strict=True))
        for payouts in product((0, 10000), repeat=n)
    ]
    assert stats["if_pending_lose"] == min(outcomes) / 10000
    assert stats["if_pending_win"] == max(outcomes) / 10000
    assert sum(r["estimated_fee"] is None for r in rows) == n
    page = dashboard.generate_html()
    assert ("If all lose" in page) == bool(n)
    assert ("If all win" in page) == bool(n)
    assert private_db.read_bytes() == before


def test_empty_ledger_does_not_imply_a_zero_percent_win_rate(private_db):
    page = dashboard.generate_html()
    assert "No paper signals yet." in page and "Waiting for settlement" in page
    assert "0.0%" not in page
    signal()
    page = dashboard.generate_html()
    assert "No paper signals yet." not in page
    assert "Waiting for settlement" in page and "If all lose" in page
    assert "−$0.52" in page and "$0.48" in page


def test_market_details_are_excluded_from_the_print_layout(private_db):
    tracker.settle_signal(signal(), 1)
    html = dashboard.generate_html()
    assert "connect-src 'none'" in html
    assert 'id="history"' in html
    assert "@media print" in html and "Print" in html
    assert "private operator note" in html and "private method" in html


def test_the_chart_has_one_step_per_instant_even_with_different_offsets():
    rows = example.signals()[:3]
    rows[0]["settled_at"] = "2026-06-06T23:00:00Z"
    rows[1]["settled_at"] = "2026-06-07T04:30:00+05:30"
    rows[2]["settled_at"] = "2026-06-06T23:00:00.000001Z"
    signals, _ = review_rows(rows, example.AS_OF)
    expected = [(0, 0), (-0.22, -0.26), (0.41, 0.35)]
    assert dashboard._series(signals) == expected
    assert dashboard._series(signals[::-1]) == expected


def test_prices_and_confidence_use_distinct_units_and_avoid_promising_a_forecast(private_db):
    sid = signal(price=0.7456)
    assert "YES · $0.7456" in dashboard.generate_html()
    tracker.settle_signal(sid, 0.7456)
    html = dashboard.generate_html()
    assert "Confidence" in html and "63%" in html
    assert "Estimated fees turn a flat result into a loss." in html
    assert "Profitable after est. fees" in html
    tracker.settle_signal(signal(), 0.51)
    assert "Estimated fees exceed the gross gain by $0.03." in dashboard.generate_html()


def test_simultaneous_records_and_large_notes_remain_separate_and_escaped():
    rows = example.signals()[:2]
    label = "x" * 500 + "</summary><img src=x>"
    for row in rows:
        row.update(timestamp="2026-06-01T01:00:00Z", market_title=label, reasoning=label)
    signals, stats = review_rows(rows, example.AS_OF)
    page = dashboard._render(signals, stats, example.AS_OF, example=False)
    assert "<img" not in page
    assert page.count("&lt;img src=x&gt;") == 4
    assert page.index("DEMO-02") < page.index("DEMO-01")


@pytest.mark.parametrize(
    ("index", "receipt"),
    [
        (0, "YES pays $1.00"),
        (1, "NO pays $0.00"),
        (3, "NO pays $1.00"),
        (5, "YES pays $0.59"),
        (6, "YES pays $0.43"),
        (7, "Entry refunded · $0.66"),
        (9, "No payout booked"),
    ],
)
def test_a_signal_explains_the_selected_side_without_settling_open_units(index, receipt):
    row = example.signals()[index]
    html = dashboard._row(row)
    assert receipt in html
    if row["outcome"] in ("pending", "void"):
        assert "Net estimate ·" not in html
        assert "YES payout ·" not in html
    else:
        assert ("YES payout ·" in html) == (row["side"] == "NO")
        assert "Net estimate ·" in html


@pytest.mark.parametrize(
    ("index", "line"),
    [
        (3, "$1.00 − $0.62 − $0.02 = $0.36"),
        (4, "$0.00 − $0.77 − $0.02 = −$0.79"),
        (6, "$0.43 − $0.43 − $0.02 = −$0.02"),
    ],
)
def test_open_the_market_to_recompute_the_result(index, line):
    assert line in dashboard._row(example.signals()[index])


def test_no_scalar_uses_one_minus_the_yes_payout_and_does_not_hide_extra_precision(private_db):
    sid = tracker.log_signal("F", "A test", "NO", 0.3456, 0.5, "")
    tracker.settle_signal(sid, 0.6543)
    html = dashboard.generate_html()
    assert "YES payout · $0.6543" in html and "NO pays $0.3457" in html
    assert "$0.3457 − $0.3456 − $0.02 = −$0.0199" in html
    # Historical raw entries can carry more than four places. Never
    # imply that rounded display amounts add exactly to the stored net.
    other = signal(price=0.34566)
    tracker.settle_signal(other, 0.34574)
    html = dashboard._row(next(row for row in read_report()[0] if row["id"] == other))
    assert "Rounded gross" in html and "$0.0001 − $0.02 = −$0.0199" in html
    assert "$0.3457 − $0.3457" not in html


def test_generate_files_without_whitespace_only_lines_or_zero_denominators(private_db):
    pages = [dashboard.generate_html()]
    sid = signal()
    pages.append(dashboard.generate_html())
    tracker.settle_signal(sid, None, void=True)
    pages.append(dashboard.generate_html())
    tracker.settle_signal(signal(), 1)
    pages.append(dashboard.generate_html())
    rows, stats = review_rows(example.signals(), example.AS_OF)
    pages.append(dashboard._render(rows, stats, example.AS_OF, example=True))
    for page in pages:
        assert not any(line.rstrip() != line for line in page.splitlines())
        assert "<dd>0 of 0</dd>" not in page
