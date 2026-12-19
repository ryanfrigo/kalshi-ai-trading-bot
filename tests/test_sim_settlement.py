"""Synthetic simulator callbacks may supply outcomes without using a cache."""
from copy import deepcopy
from datetime import timedelta
from decimal import localcontext, Inexact
import pytest

from kalshi_toolbox.sim import SimExchange, format_report, replay, summarize
from tests.test_sim import T0, buy_yes, outcome, row


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize(
    "bad",
    [
        {"yes_value": float("nan")},
        {"yes_value": 1.01},
        {"yes_value": False},
        {"yes_value": -0.01},
        {"yes_value": "1"},
        {"yes_value": None},
        {"result": "void"},
        {"result": "no"},
        {"settled_ts": "bad"},
        {"settled_ts": "2030-01-10T00:00:00"},
        {"settled_ts": T0.isoformat()},
        {"settled_ts": (T0 - timedelta(seconds=1)).isoformat()},
        {"market_ticker": "A"},
        {"ticker": "A"},
        {"settlement_value": 0},
    ],
)
async def test_invalid_second_payout_cannot_mutate_cash_trades_or_either_lot(late, bad):
    ex = SimExchange()
    ex.load_day(T0, [row("A"), row("B")])
    for ticker in ("A", "B"):
        await ex.place_order(ticker=ticker, side="no", action="buy", count=3, type_="market")
    if not late:
        ex.load_day(T0 + timedelta(days=6), [])
    saved = deepcopy(vars(ex))
    with pytest.raises(ValueError):
        ex.settle({"A": outcome(0), "B": {**outcome(1), **bad}}, final=late)
    assert vars(ex) == saved
    assert len(ex.settle({"A": outcome(0), "B": outcome(1)}, final=late)) == 2
    assert not ex.positions


@pytest.mark.parametrize(
    "side,yes,count,cents",
    [
        ("yes", 0.009999, 1, 0),
        ("no", 0.990001, 1, 0),
        ("yes", 0.019999, 2, 3),
        ("no", 0.980001, 2, 3),
        ("yes", 0.0075, 4, 3),
        ("no", 0.9925, 4, 3),
        ("yes", 0.29, 1, 29),
        ("no", 0.71, 1, 29),
    ],
)
async def test_fractional_payout_is_floored_once_on_the_held_lot(side, yes, count, cents):
    ex = SimExchange()
    ex.load_day(T0, [row()])
    await ex.place_order(ticker="M-1", side=side, action="buy", count=count, type_="market")
    cost = ex.cash_cents
    with localcontext() as ctx:
        ctx.prec = 2
        ctx.traps[Inexact] = True
        (trade,) = ex.settle({"M-1": {**outcome(yes), "result": "scalar"}}, final=True)
    assert ex.cash_cents == cost + cents
    assert trade["won"] is None
    assert trade["proceeds"] == cents / 100


@pytest.mark.parametrize("yes", [0, 1])
async def test_scalar_endpoints_have_no_binary_win_label(yes):
    payouts = {"M-1": {**outcome(yes), "result": "scalar"}}
    result = await replay([(T0, [row()])], buy_yes, payouts)
    assert result.trades[0]["won"] is None
    summary = summarize(result)
    assert summary["binary_settled"] == summary["paired_n"] == 0
    assert "win_rate" not in summary
    assert summary["by_category"]["Cat"]["binary_settled"] == 0
    assert "no binary outcomes" in format_report(summary)


async def test_payouts_close_by_time_even_if_positions_were_opened_in_reverse():
    days = [(T0, [row("LATE"), row("EARLY")])]
    outcomes = {"LATE": outcome(1, day=6), "EARLY": {**outcome(0.5, day=1), "result": "scalar"}}
    result = await replay(days, buy_yes, outcomes)
    assert [t["ticker"] for t in result.trades] == ["EARLY", "LATE"]
    summary = summarize(result)
    assert summary["by_category"]["Cat"]["n"] == 2
    assert "binary wins=1/1" in format_report(summary)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        None,
        {"yes_value": 1, "settled_ts": "bad"},
        {"yes_value": 0, "result": "yes", "settled_ts": outcome(1)["settled_ts"]},
    ],
)
async def test_programmatic_input_fails_before_strategy_and_journal(tmp_path, bad):
    def decide(_):
        pytest.fail("invalid outcome reached strategy")

    with pytest.raises(ValueError):
        await replay([(T0, [row()])], decide, {"M-1": bad}, workdir=str(tmp_path))
    assert not list(tmp_path.iterdir())


async def test_decision_cannot_rewrite_the_payout_after_replay_begins():
    outcomes = {"M-1": outcome(0)}

    def decide(market):
        outcomes["M-1"].update(outcome(1))
        return buy_yes(market)

    result = await replay([(T0, [row()])], decide, outcomes)
    assert result.trades[0]["proceeds"] == 0


@pytest.mark.parametrize(
    "field",
    [
        "result",
        "settlement_value",
        "settlement_value_dollars",
        "pnl",
        "won",
        "yes_value",
        "settled_ts",
    ],
)
async def test_decision_never_receives_a_known_outcome_field(field):
    def decide(_):
        pytest.fail("outcome in strategy input")

    with pytest.raises(ValueError):
        await replay([(T0, [row(**{field: 0})])], decide)
