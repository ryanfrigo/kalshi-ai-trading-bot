"""The model invoice belongs to the request time, independent of executions."""

from dataclasses import replace
from datetime import timedelta

import pytest

from kalshi_toolbox.paper.forecasts import Request, RequestLog
from kalshi_toolbox.paper.holdout import check_holdout
from kalshi_toolbox.paper.study import Forecast, Limits, differences, evaluate
from kalshi_toolbox.workbench import Rule
from tests.test_paper_study import T, paid, snap

RULE = Rule("forecast", cost=99)


def call(key, cost, *, when=0, answer=None, ticker="SIM-1", pct=70):
    reply = None if answer is None else Forecast(ticker, T + timedelta(seconds=answer), pct)
    return Request(key, ticker, T + timedelta(seconds=when), cost, reply)


def replay(*calls, books=None, outcomes=(), cash=100000):
    return evaluate(books or [snap()], RequestLog(calls), outcomes, rule=RULE, limits=Limits(cash=cash))


def test_reusing_an_answer_never_multiplies_charges():
    run = replay(
        call("one", 101, answer=0, pct=40),
        books=[snap(second=i) for i in range(3)],
    )
    assert [row["reason"] for row in run.rows] == ["edge"] * 3
    assert [row["forecast_cost_cents"] for row in run.rows] == [1, 0, 0]
    assert run.summary["net_microusd"] == -101 and run.summary["net_cents"] == -1


def test_gaps_nonresponses_and_calls_after_the_last_quote_still_cost_money():
    run = replay(
        call("timeout", 6000), call("retry", 4000, when=2, answer=3),
        call("late", 1, when=4), books=[snap(book=None), snap(second=1)],
    )
    assert run.summary["forecast_cost_cents"] == 2
    assert run.summary["cost_after_last_quote_cents"] == 1
    assert run.summary["requests"] == 3 and run.summary["unanswered_requests"] == 2
    assert run.summary["net_microusd"] == -10001 and run.summary["trades"] == 0
    assert run.summary["realized_drawdown_cents"] == 2
    assert run.summary["ending_cash_cents"] == 99998


def test_settlement_can_fund_an_attempt_at_the_same_instant_but_never_earlier():
    order = call("first", 0, answer=0)
    settled = paid()
    at = call("second", 1, when=3650)
    args = dict(outcomes=[settled], cash=209)
    assert replay(order, at, **args).summary["ending_cash_cents"] == 499
    with pytest.raises(ValueError, match="cash"):
        replay(order, replace(at, at=at.at - timedelta(microseconds=1)), **args)


def test_fractional_charges_leave_only_spendable_cents_and_pending_net_is_withheld():
    order = call("first", 1, answer=0)
    assert replay(order, cash=209).rows[0]["reason"] == "cash"
    open_report = replay(order, cash=210)
    assert open_report.rows[0]["filled"] == 5
    assert open_report.summary["net_cents"] is None and open_report.summary["net_microusd"] is None
    assert differences(open_report, replay(), stress=True) == {
        "net_difference_cents": None, "net_difference_microusd": None,
        "difference_without_best_event_cents": None,
    }


def test_holdout_never_imports_an_earlier_request_or_a_future_completion():
    books = [snap("A", 0, "EA"), snap("B", 10, "EB"), snap("B", 12, "EB")]
    calls = RequestLog((
        call("A0", 20000, answer=10, ticker="A"),
        call("B0", 10000, when=9, answer=10, ticker="B"),
        call("B1", 3000, when=11, answer=12, ticker="B"),
    ))
    result = check_holdout(books, calls, [paid("B")], rule=RULE, other=RULE, percent=50)
    early = result["earlier"]["summary"]
    assert early["unanswered_requests"] == 1 and early["net_cents"] == -2
    for part in [result["holdout"], *result["stress"]]:
        assert part["summary"]["forecast_cost_microusd"] == 3000
        assert part["summary"]["requests"] == 1 and part["summary"]["reasons"]["missing"] == 1
        assert part["net_difference_microusd"] == 0


def test_itemized_holdout_without_calls_never_falls_back_to_rule_cost():
    books = [snap("A", 0, "EA"), snap("B", 1, "EB")]
    result = check_holdout(books, RequestLog((call("A", 7, ticker="A"),)), rule=RULE, percent=50)
    empty = result["holdout"]["summary"]
    assert empty["requests"] == 0 and empty["forecast_cost_cents"] == 0


def test_exact_invoice_and_event_stress_are_independent_of_input_order():
    books = [snap("A", 0, "EA"), snap("B", 0, "EB")]
    outcomes = [paid("A"), paid("B", False)]
    first = call("A", 10001, answer=0, ticker="A")
    second = call("B", 9999, answer=0, ticker="B")
    a = replay(first, second, books=books, outcomes=outcomes)
    b = replay(second, first, books=books, outcomes=outcomes)
    assert a == b
    assert a.summary["net_microusd"] == 800000 and a.summary["net_cents"] == 80
    # Remove the winning event and its charge. The losing one cost 209 cents + 9999 micros.
    assert a.summary["without_best_event_cents"] == -210
    right = replay(books=books, outcomes=outcomes)
    delta = differences(a, right, stress=True)
    assert delta["difference_without_best_event_cents"] == -210


def test_public_api_rejects_unmatched_or_duplicate_attempts_even_without_replies():
    with pytest.raises(ValueError, match="Unmatched request"):
        replay(call("one", 1, ticker="UNKNOWN"))
    with pytest.raises(ValueError, match="Duplicate request"):
        replay(call("one", 1), call("one", 2))
    with pytest.raises(ValueError, match="Invalid request response"):
        replace(call("one", 1, answer=1), ticker="SIM-OTHER")
    with pytest.raises(ValueError, match="Invalid request cost"):
        call("one", True)
