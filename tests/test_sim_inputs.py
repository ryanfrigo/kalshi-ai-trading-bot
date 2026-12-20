"""A bad input must leave the simulated account untouched."""

from copy import deepcopy
from decimal import Decimal, localcontext
from unittest.mock import Mock

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError
from kalshi_toolbox.sim import SimExchange, replay
from kalshi_toolbox.sim.commands import run_backtest
from tests.test_sim import T0, buy_yes, row

INVALID_CASH = (
    0,
    True,
    -1,
    0.001,
    0.015,
    7.999,
    123.451,
    1e30,
    "5",
    None,
    float("nan"),
    float("inf"),
)


async def test_unknown_market_errors_omit_the_untrusted_input():
    ex = SimExchange()
    value = "EXAMPLE-HIDDEN"
    with pytest.raises(KalshiAPIError) as read:
        await ex.get_market(value)
    with pytest.raises(KalshiAPIError) as buy:
        await ex.place_order(ticker=value, side="yes", action="buy", count=3, yes_price=35)
    assert value not in str(read.value) + str(buy.value)


@pytest.mark.parametrize(
    "decision",
    [
        "HIDDEN",
        {"side": "HIDDEN"},
        {"side": "yes", "est_prob": "HIDDEN"},
        {"side": "yes", "est_prob": 10**400},
        {"side": "no", "est_prob": 42},
    ],
)
async def test_decision_validation_errors_omit_identifiers_and_raw_values(decision):
    with pytest.raises(ValueError, match="decide") as error:
        await replay([(T0, [row("HIDDEN-MARKET")])], lambda _: decision)
    assert "HIDDEN" not in str(error.value) and "42" not in str(error.value)


@pytest.mark.parametrize("cash", INVALID_CASH)
async def test_invalid_starting_amount_never_silently_changes(cash, tmp_path):
    with pytest.raises(ValueError, match="cash"):
        SimExchange(cash=cash)
    with pytest.raises(ValueError, match="cash"):
        await replay([], buy_yes, cash=cash, workdir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("cap", [0, -0.2, 1.1, float("nan"), True, "0.1", None])
async def test_invalid_cap_aborts_before_any_decisions(tmp_path, cap):
    decide = Mock(return_value=None)
    with pytest.raises(ValueError, match="max_position_pct"):
        await replay([(T0, [row()])], decide, max_position_pct=cap, workdir=tmp_path)
    decide.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("cash", [0.01, 0.29, 0.57, 1.02, 100, 251.16, Decimal("127.50")])
async def test_no_pnl_for_a_replay_with_no_orders(cash):
    with localcontext() as ctx:
        ctx.prec = 2
        run = await replay([], buy_yes, cash=cash)
    assert run.start_cash == run.end_cash == run.end_equity == float(cash)
    assert type(run.start_cash) is float


@pytest.mark.parametrize(
    "bad",
    [
        {"cash": 1.001},
        {"cash": float("inf")},
        {"count": 0},
        {"count": True},
        {"max_orders_per_day": -1},
        {"require_depth": 1},
    ],
)
def test_preflight_refuses_settings_before_loading_user_code(monkeypatch, tmp_path, bad):
    loader = Mock(side_effect=AssertionError("strategy should not execute"))
    monkeypatch.setattr("kalshi_toolbox.sim.commands.load_decide", loader)
    lines = []
    assert run_backtest("example.py", corpus_dir=str(tmp_path), out=lines.append, **bad) == 1
    assert len(lines) == 1
    assert any(word in lines[0].lower() for word in ("cash", "count", "depth", "limit"))
    loader.assert_not_called()


@pytest.mark.parametrize(
    "bad",
    [
        {"side": "unknown"},
        {"side": "NO"},
        {"action": "slle"},
        {"action": None},
        {"type_": "other"},
        {"type_": "limit", "yes_price": None},
        {"type_": "market", "yes_price": 0.38},
        {"count": True},
        {"count": 0},
        {"count": 1.9},
        {"count": 2.0},
        {"count": "2"},
        {"count": -1},
        {"count": None},
        {"yes_price": 38.5},
        {"yes_price": "38"},
        {"yes_price": True},
        {"yes_price": -1},
        {"yes_price": 100},
        {"yes_price": 0},
        {"no_price": 62},
        {"side": "no"},
        {"count_fp": "3.25"},
        {"yes_price_dollars": "0.50"},
        {"post_only": True},
        {"ticker": []},
        {"ticker": "A\nB"},
    ],
)
async def test_invalid_instruction_does_not_consume_depth_or_sell_an_open_position(bad):
    ex = SimExchange(require_depth=True)
    ex.load_day(T0, [row(yes_ask_size_fp="10.00", yes_bid_size_fp="7.00")])
    await ex.place_order(ticker="M-1", side="yes", action="buy", count=5, yes_price=40)
    before = deepcopy(vars(ex))
    sell = {"ticker": "M-1", "side": "yes", "action": "sell", "count": 2, "yes_price": 38}
    with pytest.raises(ValueError):
        await ex.place_order(**{**sell, **bad})
    assert vars(ex) == before
    order = (await ex.place_order(**sell))["order"]
    assert order["order_id"] == "SIM-2" and order["fill_count_fp"] == "2.00"
