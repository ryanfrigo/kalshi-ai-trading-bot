"""Exercise a shared SQLite database with competing coroutines and a recording fake."""

import asyncio
import sqlite3
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.jobs.execute import execute_position, process_candidate
from kalshi_toolbox.utils.database import DatabaseManager, Position
from tests.market_fixtures import active_market, bid_book


def candidate(side="YES", **fields):
    return Position(
        market_id="DEMO-A",
        side=side,
        entry_price=0.55,
        quantity=4,
        timestamp=datetime.now(timezone.utc),
        **fields,
    )


def rows(db, query):
    with sqlite3.connect(db.db_path) as conn:
        return conn.execute(query).fetchall()


@pytest.fixture
async def job(monkeypatch, tmp_path):
    monkeypatch.setattr(settings.trading, "live_trading_enabled", True)
    monkeypatch.setattr(settings.trading, "paper_trading_mode", False)
    db = DatabaseManager(str(tmp_path / "claims.db"))
    await db.initialize()
    client = AsyncMock()
    market = active_market("DEMO-A", bid="0.48", ask="0.52")
    client.get_market.return_value = {"market": market}
    client.get_orderbook.return_value = bid_book(market)
    client.get_balance.return_value = {"balance": 10_000}

    async def accept(**request):
        return {
            "order_id": "order-" + request["side"],
            "client_order_id": request["client_order_id"],
            "fill_count": "4.00",
            "remaining_count": "0.00",
            "average_fill_price": "0.50",
            "average_fee_paid": "0.0175",
        }

    client.place_order.side_effect = accept
    return db, client


async def test_only_one_worker_can_reserve_either_side_of_one_market(job):
    db, client = job
    outcomes = await asyncio.gather(
        *(
            process_candidate(candidate(side), True, DatabaseManager(db.db_path), client)
            for side in ["YES", "NO"] * 3
        )
    )
    client.place_order.assert_awaited_once()
    assert outcomes.count(True) == 1 and outcomes.count(None) == 5
    side = client.place_order.await_args.kwargs["side"].upper()
    assert rows(db, "SELECT side, live FROM positions") == [(side, 1)]
    assert rows(db, "SELECT side, state FROM entry_receipts") == [(side, "filled")]


@pytest.mark.parametrize("stage", ["insert", "quote", "balance", "claim", "response"])
async def test_moving_input_cannot_move_a_database_claim(job, stage):
    db, client = job
    pos = candidate()
    insert = db.add_position
    claim = db.begin_entry
    answer = client.place_order.side_effect

    def edit(point):
        if point == stage:
            pos.id = 404
            pos.market_id = "CHANGED"

    async def add(*args, **kwargs):
        result = await insert(*args, **kwargs)
        edit("insert")
        return result

    async def quote(*args):
        edit("quote")
        return client.get_market.return_value

    async def balance():
        edit("balance")
        return client.get_balance.return_value

    async def begin(*args, **kwargs):
        result = await claim(*args, **kwargs)
        edit("claim")
        return result

    async def settled(**request):
        edit("response")
        return await answer(**request)

    db.add_position = add
    db.begin_entry = begin
    client.get_market.side_effect = quote
    client.get_balance.side_effect = balance
    client.place_order.side_effect = settled
    assert not await process_candidate(pos, True, db, client)
    assert pos.id == 404 and pos.market_id == "CHANGED" and not pos.live
    if stage == "response":
        client.place_order.assert_awaited_once()
        assert rows(db, "SELECT market_id, live FROM positions") == [("DEMO-A", 1)]
        assert rows(db, "SELECT market_id, state FROM entry_receipts") == [("DEMO-A", "filled")]
    else:
        client.place_order.assert_not_awaited()
        assert rows(db, "SELECT market_id, live FROM positions") == [("DEMO-A", 0)]
        expected = [("rejected",)] if stage == "claim" else []
        assert rows(db, "SELECT state FROM entry_receipts") == expected


@pytest.mark.parametrize(
    "edits",
    [
        {"id": 1},
        {"id": True},
        {"live": True},
        {"live": None},
        {"market_id": "DEMO-A?wrong"},
        {"side": "yes"},
        {"timestamp": None},
        {"quantity": True},
        {"quantity": 10**17},
        {"quantity": 1.25},
        {"status": "closed"},
        {"entry_price": False},
        {"exit_request_id": "earlier"},
        {"exit_order_id": "other"},
        {"exit_order_read_failures": 0},
        {"exit_order_filled": 0.0},
    ],
)
async def test_malformed_or_reused_candidates_leave_no_rows(job, edits):
    db, client = job
    pos = candidate()
    for field, value in edits.items():
        setattr(pos, field, value)
    assert await process_candidate(pos, True, db, client) is None
    assert rows(db, "SELECT * FROM positions") == []
    assert not client.mock_calls


@pytest.mark.parametrize(
    "change",
    [
        "timestamp='2001-01-01T00:00:00'",
        "stop_loss_price=0.4",
        "take_profit_price=0.7",
        "max_hold_hours=1",
        "target_confidence_change=0.1",
        "confidence=0.8",
        "strategy='changed'",
        "exit_request_id='unclear'",
        "exit_order_id='resting'",
        "exit_order_read_failures=1",
        "exit_order_filled=2",
    ],
)
async def test_stored_candidate_changes_before_claim_are_not_overwritten(job, change):
    db, client = job
    pos = candidate()
    pos.id = await db.add_position(pos)
    with sqlite3.connect(db.db_path) as conn:
        conn.execute(f"UPDATE positions SET {change} WHERE id=?", (pos.id,))
    assert not await execute_position(pos, True, db, client)
    assert rows(db, "SELECT * FROM entry_receipts") == []
    client.place_order.assert_not_called()


@pytest.mark.parametrize("status", ["open", "pending", "unexpected"])
async def test_another_side_inserted_before_the_claim_blocks_dispatch(job, status):
    db, client = job
    pos = candidate()
    pos.id = await db.add_position(pos)
    other = candidate("NO", status=status)
    assert await db.add_position(other)  # General import before the order claim.
    assert not await execute_position(pos, True, db, client)
    assert rows(db, "SELECT * FROM entry_receipts") == []
    client.place_order.assert_not_awaited()


@pytest.mark.parametrize("status", ["pending", "review"])
async def test_an_unresolved_claim_survives_a_missing_position_cache(job, status):
    db, client = job
    other = candidate("NO")
    other.id = await db.add_position(other)
    assert await db.begin_entry(other, "uncertain", 52)
    with sqlite3.connect(db.db_path) as conn:
        conn.execute("UPDATE entry_receipts SET state=?", (status,))
        conn.execute("DELETE FROM positions WHERE id=?", (other.id,))
    assert not await process_candidate(candidate(), True, db, client)
    client.place_order.assert_not_called()
    assert rows(db, "SELECT state FROM entry_receipts") == [(status,)]
    assert rows(db, "SELECT * FROM positions") == []


@pytest.mark.parametrize(
    "table, change",
    [
        ("positions", "timestamp='2001-01-01T00:00:00'"),
        ("positions", "entry_price=0.44"),
        ("positions", "stop_loss_price=0.44"),
        ("positions", "max_hold_hours=10"),
        ("positions", "exit_order_id='attached'"),
        ("entry_receipts", "limit_cents=40"),
        ("entry_receipts", "order_id='unrelated'"),
        ("entry_receipts", "fill_count='3.75'"),
        ("entry_receipts", "average_price='0.5'"),
        ("entry_receipts", "average_fee='0.20'"),
    ],
)
async def test_changed_pending_terms_keep_the_claim_for_review(job, table, change):
    db, client = job
    accept = client.place_order.side_effect

    async def while_in_flight(**request):
        with sqlite3.connect(db.db_path) as conn:
            conn.execute(f"UPDATE {table} SET {change}")
        return await accept(**request)

    client.place_order.side_effect = while_in_flight
    assert not await process_candidate(candidate(), True, db, client)
    assert rows(db, "SELECT state FROM entry_receipts") == [("pending",)]
    assert rows(db, "SELECT live FROM positions") == [(0,)]
    assert not await process_candidate(candidate("NO"), True, db, client)
    client.place_order.assert_awaited_once()


async def test_an_exchange_id_cannot_serve_as_both_entry_and_exit(job):
    db, client = job
    with sqlite3.connect(db.db_path) as conn:
        conn.execute(
            """INSERT INTO exit_receipts
            (client_order_id,position_id,market_id,side,entry_time,entry_price,
             starting_quantity,requested_count,limit_cents,state,order_id,remaining)
            VALUES ('first',99,'OTHER','YES','2001-01-01',0.4,'1','1',50,'terminal','order-yes','0')"""
        )
    assert not await process_candidate(candidate(), True, db, client)
    client.place_order.assert_awaited_once()
    assert rows(db, "SELECT state FROM entry_receipts") == [("pending",)]
    assert rows(db, "SELECT live FROM positions") == [(0,)]


@pytest.mark.parametrize("field", ["market_id='OTHER'", "side='NO'", "requested_count=100"])
async def test_a_different_pending_request_cannot_be_released_by_a_nonfill(job, field):
    db, client = job

    async def empty(**request):
        with sqlite3.connect(db.db_path) as conn:
            conn.execute(f"UPDATE entry_receipts SET {field}")
        return {"order_id": "empty", "fill_count": "0.00", "remaining_count": "0.00"}

    client.place_order.side_effect = empty
    assert not await process_candidate(candidate(), True, db, client)
    client.place_order.assert_awaited_once()
    assert rows(db, "SELECT state FROM entry_receipts") == [("pending",)]


@pytest.mark.parametrize("state", ["partial", "filled"])
async def test_a_fill_requires_a_bound_snapshot_and_limit(job, state):
    from kalshi_toolbox.utils.entry_receipts import EntryReceipt

    db, client = job
    pos = candidate()
    pos.id = await db.add_position(pos)
    assert await db.begin_entry(pos, "first", 52)
    with pytest.raises(ValueError):
        await db.finish_entry(pos.id, "first", EntryReceipt(state, "o1", "4.00", "0.50"))
    assert rows(db, "SELECT state FROM entry_receipts") == [("pending",)]
    assert not client.mock_calls
