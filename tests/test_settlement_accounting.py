"""Settlement is one local transaction. No exchange client is constructed."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock

import aiosqlite
import pytest

from kalshi_toolbox.jobs import execute, track
from kalshi_toolbox.utils.database import DatabaseManager, Position


@pytest.fixture
def exchange(monkeypatch):
    client = AsyncMock()
    monkeypatch.setattr(track, "KalshiClient", lambda: client)
    for name in ("place_profit_taking_orders", "place_stop_loss_orders"):
        monkeypatch.setattr(execute, name, AsyncMock(return_value={"orders_placed": 0}))
    return client


async def position(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "positions.db"))
    await db.initialize()
    pos = Position(
        market_id="EXAMPLE",
        side="NO",
        entry_price=0.60,
        quantity=10,
        timestamp=datetime.now(),
        live=True,
        strategy="example",
    )
    pos.id = await db.add_position(pos)
    return db, pos


def settled(ticker):
    return {
        "market": {
            "ticker": ticker,
            "status": "finalized",
            "result": "no",
            "settlement_ts": datetime.now(timezone.utc).isoformat(),
        }
    }


@pytest.mark.asyncio
async def test_exit_created_during_settlement_lookup_protects_the_original_inventory(
    tmp_path, exchange
):
    db, pos = await position(tmp_path)

    async def pending(ticker):
        await db.set_exit_order(pos.id, "coid:delayed", None)
        return settled(ticker)

    exchange.get_market.side_effect = pending
    await track.run_tracking(db_manager=db, live=True)
    assert await db.get_all_trade_logs() == []
    (saved,) = await db.get_open_live_positions()
    assert saved.exit_order_id == "coid:delayed"
    exchange.place_order.assert_not_awaited()
    exchange.cancel_order.assert_not_awaited()


@pytest.mark.asyncio
async def test_changed_entry_basis_requires_new_settlement_read(tmp_path, exchange):
    db, pos = await position(tmp_path)

    async def revise(ticker):
        await db.update_position_to_live(pos.id, .65)
        return settled(ticker)

    exchange.get_market.side_effect = revise
    await track.run_tracking(db_manager=db, live=True)
    assert await db.get_all_trade_logs() == []
    (latest,) = await db.get_open_live_positions()
    assert latest.entry_price == .65
    exchange.get_market.side_effect = settled
    await track.run_tracking(db_manager=db, live=True)
    (log,) = await db.get_all_trade_logs()
    assert log.entry_price == .65 and log.pnl == pytest.approx(3.50)


@pytest.mark.asyncio
async def test_failed_close_cannot_leave_an_orphan_log_or_duplicate_the_retry(tmp_path, exchange):
    db, pos = await position(tmp_path)
    exchange.get_market.side_effect = settled
    async with aiosqlite.connect(db.db_path) as conn:
        await conn.execute(
            """
            CREATE TRIGGER failed_close BEFORE UPDATE OF status ON positions
            BEGIN SELECT RAISE(ABORT, 'simulated write error'); END;
        """
        )
        await conn.commit()
    await track.run_tracking(db_manager=db, live=True)
    assert await db.get_all_trade_logs() == []
    assert len(await db.get_open_live_positions()) == 1
    async with aiosqlite.connect(db.db_path) as conn:
        await conn.execute("DROP TRIGGER failed_close")
        await conn.commit()
    await track.run_tracking(db_manager=db, live=True)
    await track.run_tracking(db_manager=db, live=True)
    assert await db.get_open_live_positions() == []
    (log,) = await db.get_all_trade_logs()
    # The position label alone cannot attribute a payout to a strategy.
    assert log.quantity == pos.quantity and log.strategy is None
    assert pos.strategy not in await db.get_performance_by_strategy()
    assert log.pnl == pytest.approx(4.00)
    exchange.place_order.assert_not_awaited()
    exchange.cancel_order.assert_not_awaited()
