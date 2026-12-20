from datetime import datetime, timedelta, timezone

import pytest

from kalshi_toolbox.paper.books import Top
from kalshi_toolbox.paper.study import (
    Forecast,
    Limits,
    Outcome,
    Snapshot,
    evaluate,
    synthetic,
)
from kalshi_toolbox.workbench import Rule, demo, replay

T = datetime(2031, 1, 1, 12, tzinfo=timezone.utc)
BOOK = Top(4000, 6200, 500, 900)
BUY = Rule("yes", limit=40, size=5)


def snap(ticker="SIM-1", second=0, event="SIM", book=BOOK):
    return Snapshot(ticker, event, T + timedelta(seconds=second), T + timedelta(hours=1), book)


def paid(ticker="SIM-1", yes=True, second=3650):
    return Outcome(ticker, T + timedelta(seconds=second), yes)


def forecast(ticker="SIM-1", second=0, yes_pct=55):
    return Forecast(ticker, T + timedelta(seconds=second), yes_pct)


@pytest.mark.parametrize(
    "rule",
    [
        BUY,
        Rule("no", limit=90, size=12, move=1),
        Rule("forecast", min_edge=1, move=1, size=3, cost=2),
        Rule("forecast", limit=1, cost=3),
    ],
)
def test_paper_session_matches_the_same_python_download_row_for_row(rule):
    for sample in range(1, 7):
        report = evaluate(*synthetic(sample), rule=rule)
        original = list(replay(demo(sample), rule))
        assert report.summary["net_cents"] == original[-1].total
        assert [r["filled"] for r in report.rows] == [r.filled for r in original]
        assert [r["reason"] for r in report.rows] == [r.reason for r in original]
        assert report.summary["forecast_cost_cents"] == sum(r.cost for r in original)
        assert report.summary["fees_cents"] == sum(r.fee for r in original)
        assert report.summary["open_positions"] == 0


def test_a_future_model_answer_is_not_an_entry_and_a_stale_answer_costs_money():
    rule = Rule("forecast", cost=1)
    for stamp, reason in [(1, "missing"), (-301, "stale")]:
        report = evaluate([snap()], [forecast(second=stamp)], [paid()], rule=rule)
        assert report.rows[0]["reason"] == reason
        assert report.summary["net_cents"] == -1
        assert report.summary["scored_markets"] == 0


def test_latest_admissible_forecast_is_used_without_a_future_label():
    rule = Rule("forecast", cost=1)
    inputs = [forecast(second=-300, yes_pct=24), forecast(second=-1), forecast(second=1, yes_pct=1)]
    yes = evaluate([snap()], inputs, [paid()], rule=rule)
    no = evaluate([snap()], inputs, [paid(yes=False)], rule=rule)
    assert yes.rows == no.rows
    assert yes.rows[0]["filled"] == 5
    assert yes.summary["net_cents"] == 290
    assert no.summary["net_cents"] == -210
    assert yes.summary["forecast_brier"] == 0.2025
    assert yes.summary["midpoint_brier"] == 0.3721


def test_skipped_markets_still_count_in_calibration_only_once():
    rule = Rule("forecast", limit=1, cost=3)
    report = evaluate([snap(), snap(second=1)], [forecast()], [paid()], rule=rule)
    assert report.summary["net_cents"] == -6
    assert report.summary["scored_markets"] == 1
    assert report.summary["trades"] == 0


def test_cash_and_event_reservations_release_only_at_settlement():
    books = [snap(), snap("SIM-2", 1), snap("ALT-1", 2, "ALT")]
    outcomes = [paid(), paid("SIM-2"), paid("ALT-1", False)]
    constrained = evaluate(books, [], outcomes, rule=BUY, limits=Limits(300, 300, 300))
    assert [r["reason"] for r in constrained.rows] == ["filled", "event_cap", "cash"]
    assert constrained.summary["min_cash_cents"] == 91
    assert constrained.summary["net_cents"] == 291
    earlier = evaluate(
        books, [], [paid(second=1), *outcomes[1:]], rule=BUY, limits=Limits(300, 300, 300)
    )
    assert [r["reason"] for r in earlier.rows] == ["filled"] * 3
    assert earlier.summary["net_cents"] == 373
    assert earlier.summary["traded_events"] == 2


def test_partial_and_open_positions_are_kept_separate_from_final_profit():
    report = evaluate(
        [snap(), snap(second=1), snap("SIM-2", 2, book=Top(4005, 6200, 150, 1100))],
        [],
        [paid()],
        rule=Rule("yes", limit=50, size=5),
    )
    assert [r["reason"] for r in report.rows] == ["filled", "already_held", "partial"]
    assert report.summary["adjusted_books"] == 1
    assert report.summary["closed_pnl_cents"] == 291
    assert report.summary["open_at_cost_cents"] == 43
    assert report.summary["net_cents"] is None


def test_illiquid_books_and_order_caps_are_explicit():
    report = evaluate(
        [snap(book=None), snap("SIM-2", 1)], [], [], rule=BUY, limits=Limits(1000, 208, 500)
    )
    assert report.summary["reasons"] == {"unavailable": 1, "order_cap": 1}
    assert report.summary["fees_cents"] == 0


@pytest.mark.parametrize(
    "args",
    [
        ([snap(), snap()], [], []),
        ([snap(second=1), snap()], [], []),
        ([snap(), snap(second=1, event="ALT")], [], []),
        ([snap(), snap(second=2)], [], [paid(second=1)]),
        ([snap()], [forecast(), forecast(yes_pct=30)], []),
        ([snap()], [], [paid(), paid(yes=False)]),
        ([snap()], [], [paid(second=0)]),
        ([snap()], [], [paid(ticker="MISSING")]),
        ([snap()], [forecast(ticker="MISSING")], []),
        ([], [], []),
    ],
)
def test_inconsistent_tapes_are_never_silently_repaired(args):
    with pytest.raises(ValueError):
        evaluate(*args, rule=BUY)


@pytest.mark.parametrize(
    "make",
    [
        lambda: snap(ticker="=bad"),
        lambda: snap(event="bad name"),
        lambda: snap(second=3600),
        lambda: forecast(yes_pct=0.4),
        lambda: forecast(yes_pct=True),
        lambda: paid(yes="yes"),
        lambda: Forecast("A", T.replace(tzinfo=None), 50),
        lambda: Limits(100, 200, False),
        lambda: Limits(0, 2, 1),
    ],
)
def test_invalid_fields_cannot_reach_the_simulator(make):
    with pytest.raises(ValueError):
        make()


def test_simultaneous_settlements_do_not_invent_an_intraday_drawdown():
    books = [snap(), snap("SIM-2", 1)]
    group = [paid(), paid("SIM-2", False)]
    a = evaluate(books, [], group, rule=BUY)
    b = evaluate(books, [], reversed(group), rule=BUY)
    assert a.summary == b.summary
    assert a.summary["realized_drawdown_cents"] == 0
    assert a.summary["net_cents"] == 82
    assert a.summary["without_best_event_cents"] == 0


def test_paid_calls_never_make_cash_negative_and_reserve_cost_before_entry():
    books = [snap(), snap("SIM-2", 1)]
    out = evaluate(books, [forecast()], rule=Rule("forecast", cost=10), limits=Limits(12))
    assert out.summary["min_cash_cents"] == 2
    assert out.summary["reasons"] == {"cash": 1, "forecast_budget": 1}
    assert out.summary["net_cents"] == -10
