"""Check the actual submitted floor, evidence and side across an offline threshold pass."""

from datetime import datetime
from decimal import Decimal, Inexact, localcontext
from unittest.mock import AsyncMock, MagicMock

import pytest

from kalshi_toolbox.jobs import execute
from kalshi_toolbox.utils.database import Position
from kalshi_toolbox.utils.market_quote import MarketQuote
from tests.exit_fixtures import sell_response
from tests.market_fixtures import active_market, bid_book

PROFIT = execute.place_profit_taking_orders
STOP = execute.place_stop_loss_orders
pytestmark = pytest.mark.asyncio


def setup(*, side="YES", entry=0.40, quantity=5, market=None, **kwargs):
    pos = Position(
        market_id="DEMO",
        side=side,
        entry_price=entry,
        quantity=quantity,
        id=1,
        timestamp=datetime.now(),
        live=True,
        status="open",
    )
    db = AsyncMock()
    db.get_open_live_positions.return_value = [pos]
    db.begin_exit.return_value = db.finish_exit.return_value = True
    data = market or active_market("DEMO", **kwargs)
    ex = AsyncMock()
    ex.get_market.return_value = {"market": data}
    ex.get_orderbook.return_value = bid_book(data)
    ex._held_on_side.return_value = 5
    ex.get_orders.return_value = {"orders": [], "cursor": ""}
    ex.place_order.side_effect = lambda **k: sell_response(k)
    return db, ex


@pytest.mark.parametrize(
    "job,side,entry,threshold,cents",
    [
        (PROFIT, "YES", 0.4, 0.20, 48),
        (PROFIT, "NO", 0.4, 0.25, 50),
        (STOP, "YES", 0.6, -0.2, 48),
        (STOP, "NO", 0.625, -0.20, 50),
    ],
)
async def test_exact_gross_threshold_uses_the_bid_in_the_claim_and_the_request(
    job, side, entry, threshold, cents
):
    db, ex = setup(side=side, entry=entry)
    with localcontext() as context:
        context.prec = 2
        context.traps[Inexact] = True
        result = await job(db, ex, threshold, live=True)
    assert result == {"orders_placed": 1, "positions_processed": 1}
    sent = ex.place_order.await_args.kwargs
    assert sent[side.lower() + "_price"] == cents
    assert sent["guarded_quote"].ticker == "DEMO"
    assert db.begin_exit.await_args.args[1].limit_cents == cents
    ex.get_market.assert_awaited_once()
    ex.get_orderbook.assert_awaited_once()


@pytest.mark.parametrize(
    "job,entry,threshold",
    [
        (PROFIT, 0.4, 0.20000000001),
        (STOP, 0.6, -0.20000000001),
        (PROFIT, 0.4, True),
        (STOP, 0.6, True),
        (PROFIT, 0.4, -1),
        (STOP, 0.6, 1),
        (PROFIT, 0, 0.1),
        (STOP, 1, -0.10),
        (STOP, 0.6, float("nan")),
        (PROFIT, 0.4, "0.2"),
    ],
)
async def test_no_epsilon_or_coercion_can_create_a_sale(job, entry, threshold):
    db, ex = setup(entry=entry)
    result = await job(db, ex, threshold, live=True)
    assert result["orders_placed"] == 0
    ex.get_orderbook.assert_not_awaited()
    db.begin_exit.assert_not_awaited()
    ex.place_order.assert_not_awaited()


@pytest.mark.parametrize(
    "changed",
    [
        {"quote_time": "2000-01-01T00:00:00Z"},
        {"result": "yes"},
        {"market_type": "scalar"},
        {"bid": "0.489"},
        {"yes_bid_size_fp": "0"},
        {"yes_bid": 47},
        {"market_ticker": "OTHER"},
    ],
)
@pytest.mark.parametrize("live", [True, False])
async def test_no_unusable_quote_can_be_recorded_or_simulated(changed, live):
    db, ex = setup(**changed)
    result = await PROFIT(db, ex, Decimal("0.20"), live=live)
    assert result == {"orders_placed": 0, "positions_processed": 1}
    db.begin_exit.assert_not_awaited()
    ex.place_order.assert_not_awaited()


async def test_depth_disagrees_before_claim():
    db, ex = setup()
    ex.get_orderbook.return_value["orderbook_fp"]["yes_dollars"][0][1] = "1"
    await PROFIT(db, ex, 0.2, live=True)
    db.begin_exit.assert_not_awaited()
    ex.place_order.assert_not_awaited()


async def test_cap_intent_by_displayed_size_and_keep_remainder_open():
    db, ex = setup(yes_bid_size_fp="1.25")
    await PROFIT(db, ex, 0.2, live=True)
    assert db.begin_exit.await_args.args[1].requested == Decimal("1.25")
    assert ex.place_order.await_args.kwargs["count"] == 1.25
    assert db.finish_exit.await_args.args[2].filled == Decimal("1.25")


async def test_quote_expiry_during_claim_records_a_refusal(monkeypatch):
    db, ex = setup()

    async def claim(*a):
        monkeypatch.setattr(MarketQuote, "current", lambda self: False)
        return True

    db.begin_exit.side_effect = claim
    await PROFIT(db, ex, 0.2, live=True)
    db.begin_exit.assert_awaited_once()
    ex.place_order.assert_not_awaited()
    assert db.finish_exit.await_args.args[2].state == "rejected"


async def test_no_position_or_exception_text_in_price_diagnostics(monkeypatch):
    db, ex = setup()
    ex.get_market.side_effect = RuntimeError("private-marker")
    log = MagicMock()
    monkeypatch.setattr(execute, "get_trading_logger", lambda *_: log)
    await PROFIT(db, ex, 0.2, live=True)
    messages = str(log.method_calls)
    assert "DEMO" not in messages and "private-marker" not in messages


async def test_a_mutable_row_cannot_redirect_a_decision_during_depth_check():
    db, ex = setup()
    original = db.get_open_live_positions.return_value[0]
    unchanged = ex.get_orderbook.return_value

    async def switch(*args, **kwargs):
        # Simulate a writer changing the object after the threshold calculation.
        original.entry_price = 0.80
        return unchanged

    async def claim(snapshot, intent):
        return snapshot.entry_price == original.entry_price

    ex.get_orderbook.side_effect = switch
    db.begin_exit.side_effect = claim
    await PROFIT(db, ex, 0.20, live=True)
    db.begin_exit.assert_awaited_once()
    ex.place_order.assert_not_awaited()
