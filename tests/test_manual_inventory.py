"""Manual and imported inventory is visible to exposure checks but outside automated exits."""
from datetime import datetime
from unittest.mock import AsyncMock, patch

import pytest

from kalshi_toolbox.jobs import execute, track
from kalshi_toolbox.utils.database import DatabaseManager, Position


@pytest.mark.parametrize("strategy,reason", [
    ("manual_sync", None), ("MANUAL", None), ("external", None),
    ("mixed", None), (None, "Synced from Kalshi"),
])
async def test_import_never_reaches_exit_submission_or_cancellation(tmp_path, strategy, reason):
    db = DatabaseManager(str(tmp_path / "fixture.db"))
    await db.initialize()
    original = Position(
        "SAMPLE-1", "YES", 0.4, 5, datetime.now(), live=True,
        strategy=strategy, rationale=reason,
    )
    pid = await db.add_position(original)
    await db.set_exit_order(pid, "fixture-exit", 0)
    position, = await db.get_open_live_positions()
    client = AsyncMock()
    client.get_market.return_value = {
        "market": {"status": "active", "yes_bid_dollars": "0.70", "no_bid_dollars": "0.29"}
    }
    assert not await execute.place_sell_limit_order(position, 0.6, db, client, live=True)
    assert await execute.reconcile_resting_exit(position, client, db) == "unchanged"
    for scan in (execute.place_profit_taking_orders, execute.place_stop_loss_orders):
        results = await scan(db_manager=db, kalshi_client=client, live=True)
        assert results == {"orders_placed": 0, "positions_processed": 0}
    with patch.object(track, "KalshiClient", return_value=client):
        await track.run_tracking(db, live=True)
    for method in ("get_market", "get_order", "get_orders", "place_order", "cancel_order"):
        getattr(client, method).assert_not_awaited()
    assert await db.get_open_live_positions() == [position]
    assert await db.get_open_positions() == [position]
    assert position.exit_order_id == "fixture-exit" and position.quantity == 5
