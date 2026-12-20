"""Settlement must be backed by a fresh, unencumbered row and one atomic write."""

import asyncio
from unittest.mock import AsyncMock, patch

import aiosqlite
import pytest

from kalshi_toolbox.jobs.track import run_tracking
from tests.test_exit_outcome_unknown import Exchange, _db, _row


def market(**fields):
    return {"market": {"ticker": "UX-1", "status": "finalized", "result": "yes", **fields}}


async def track(db, exchange, live=True, count=1):
    # Isolate the last tracking pass so reads and interleavings are deterministic.
    idle = {"orders_placed": 0}
    with (
        patch("kalshi_toolbox.jobs.track.KalshiClient", return_value=exchange),
        patch("kalshi_toolbox.jobs.execute.place_stop_loss_orders", AsyncMock(return_value=idle)),
        patch("kalshi_toolbox.jobs.execute.place_profit_taking_orders", AsyncMock(return_value=idle)),
    ):
        await asyncio.gather(*(run_tracking(db_manager=db, live=live) for _ in range(count)))
    assert exchange.sent == []


async def test_two_workers_settling_the_same_contract_book_one_trade(tmp_path):
    db = await _db(tmp_path)
    exchange = Exchange()
    gate = asyncio.Barrier(2)

    async def resolved(ticker):
        await asyncio.wait_for(gate.wait(), timeout=5)
        return market()

    exchange.get_market = AsyncMock(side_effect=resolved)
    await track(db, exchange, count=2)
    assert (await _row(db))[0] == "closed"
    trade, = await db.get_all_trade_logs()
    assert trade.quantity == 10 and trade.exit_price == 1 and trade.pnl == 6


@pytest.mark.parametrize("change", [
    "exit_order_id = 'coid:fixture'", "strategy = 'manual_sync'",
    "quantity = 5", "rationale = 'Synced from Kalshi'", "live = 0",
])
async def test_data_changed_while_fetching_the_result_cannot_settle(tmp_path, change):
    db = await _db(tmp_path)
    exchange = Exchange()

    async def raced(ticker):
        async with aiosqlite.connect(db.db_path) as conn:
            await conn.execute("UPDATE positions SET " + change)
            await conn.commit()
        return market()

    exchange.get_market = AsyncMock(side_effect=raced)
    await track(db, exchange)
    exchange.get_market.assert_awaited_once()
    assert (await _row(db))[0] == "open"
    assert await db.get_all_trade_logs() == []


@pytest.mark.parametrize("operation", ["INSERT ON trade_logs", "UPDATE OF status ON positions"])
async def test_a_failed_settlement_cannot_commit_just_one_write(tmp_path, operation):
    db = await _db(tmp_path)
    async with aiosqlite.connect(db.db_path) as conn:
        await conn.execute(f"""
            CREATE TRIGGER ignored BEFORE {operation}
            BEGIN SELECT RAISE(IGNORE); END
        """)
        await conn.commit()
    await track(db, Exchange())
    assert (await _row(db))[0] == "open"
    assert await db.get_all_trade_logs() == []


@pytest.mark.parametrize("live", [False, None, 1, "true", "false"])
async def test_non_boolean_or_paper_mode_never_settles(tmp_path, live):
    db = await _db(tmp_path)
    await track(db, Exchange(), live=live)
    assert (await _row(db))[0] == "open"
    assert await db.get_all_trade_logs() == []


@pytest.mark.parametrize("reply", [
    market(ticker="OTHER"), market(ticker=None), market(error="invalid"),
    {**market(), "errors": []}, {**market(), "ticker": "OTHER"},
    market(status="closed"), market(status="determined"), market(status="amended"),
    market(status="disputed"), market(settlement_value_dollars="0.0000"),
    market(result="no", settlement_value_dollars="1.0000"), market(result="", settlement_value_dollars="0.0000"),
    {"market": {"status": "finalized", "result": "yes"}},
    market(status="unknown"), market(status="initialized"), market(status="inactive"),
    market(status=None), market(result="scalar", settlement_value_dollars=True),
    market(result="voided", settlement_value_dollars="0.00"),
    market(result="scalar", settlement_value_dollars="1e-1"),
])
async def test_only_matching_market_and_authoritative_result_can_close(tmp_path, reply):
    db = await _db(tmp_path)
    exchange = Exchange()
    exchange.get_market = AsyncMock(return_value=reply)
    await track(db, exchange)
    assert (await _row(db))[0] == "open"
    assert await db.get_all_trade_logs() == []


@pytest.mark.parametrize("status,bid", [("active", "0.30"), ("active", "0.80")])
@pytest.mark.parametrize("invalid", [
    {"ticker": "OTHER"}, {"ticker": None}, {"errors": []}, {"success": False},
    {"yes_bid_dollars": True}, {"yes_bid_dollars": "1.01"},
    {"yes_bid_dollars": "1e-1"}, {"yes_bid": 41},
])
async def test_invalid_market_cannot_trigger_automatic_sales(tmp_path, status, bid, invalid):
    db, exchange = await _db(tmp_path), Exchange()
    fields = {"status": status, "result": "", "yes_bid_dollars": bid, **invalid}
    exchange.get_market = AsyncMock(return_value=market(**fields))
    with patch("kalshi_toolbox.jobs.track.KalshiClient", return_value=exchange):
        await run_tracking(db_manager=db, live=True)
    assert not exchange.sent
    assert not (await _row(db))[2]
    assert not await db.get_all_trade_logs()
