"""Crash, stale-reader and competing-writer tests with temporary SQLite only."""

import asyncio
from dataclasses import replace
from decimal import localcontext
from unittest.mock import AsyncMock

import aiosqlite
import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError, KalshiClient, KalshiOrderOutcomeUnknown
from kalshi_toolbox.jobs.execute import (
    PENDING_EXIT_PREFIX, place_sell_limit_order, reconcile_exit_fill, reconcile_resting_exit,
)
from kalshi_toolbox.utils.database import DatabaseManager
from tests.test_exit_outcome_unknown import Exchange, _db, _get_order, _row


def ack(request, **changes):
    order = {
        "client_order_id": request["client_order_id"], "order_id": "fixture-1",
        "ticker": request["ticker"], "fill_count": "0.00", "remaining_count": "10.00",
    }
    order.update(changes)
    return {"order": order}


async def submit(db, exchange, position=None, out=None, live=True):
    if position is None:
        position, = await db.get_open_live_positions()
    return await place_sell_limit_order(position, 0.60, db, exchange, order_out=out, live=live)


async def test_interrupted_dispatch_and_stale_workers_can_never_send_twice(tmp_path):
    db = await _db(tmp_path)
    position, = await db.get_open_live_positions()
    stale = replace(position)
    exchange = Exchange()
    seen = []

    async def interrupted(**request):
        seen.append((await _row(db))[2])
        raise asyncio.CancelledError()

    exchange.place_order = AsyncMock(side_effect=interrupted)
    with pytest.raises(asyncio.CancelledError):
        await submit(db, exchange, position)
    marker = PENDING_EXIT_PREFIX + exchange.place_order.await_args.kwargs["client_order_id"]
    assert seen == [marker]
    reopened = DatabaseManager(db.db_path)
    await reopened.initialize()
    assert not await submit(reopened, exchange)
    assert not await submit(reopened, exchange, stale)
    assert (await _row(reopened))[2] == marker
    exchange.place_order.assert_awaited_once()


async def test_only_one_worker_can_claim_an_unencumbered_sale(tmp_path):
    db = await _db(tmp_path)
    position, = await db.get_open_live_positions()
    exchange = Exchange()
    exchange.place_order = AsyncMock(side_effect=lambda **request: ack(request))
    results = await asyncio.gather(*(submit(db, exchange, replace(position), {}) for _ in range(6)))
    assert sum(results) == 1
    exchange.place_order.assert_awaited_once()
    assert (await _row(db))[2].startswith(PENDING_EXIT_PREFIX)


@pytest.mark.parametrize("change", [
    "strategy = 'manual_sync'", "rationale = 'Synced from Kalshi'", "quantity = 6",
    "exit_order_id = 'another'", "live = 0", "status = 'closed'",
])
async def test_changed_local_terms_before_claim_block_the_dispatch(tmp_path, change):
    db = await _db(tmp_path)
    exchange = Exchange()

    async def swapped(**kwargs):
        async with aiosqlite.connect(db.db_path) as conn:
            await conn.execute("UPDATE positions SET " + change)
            await conn.commit()
        return {"orders": [], "cursor": ""}

    exchange.get_orders = AsyncMock(side_effect=swapped)
    exchange.place_order = AsyncMock(side_effect=lambda **request: ack(request))
    assert not await submit(db, exchange)
    exchange.place_order.assert_not_awaited()


@pytest.mark.parametrize("live", [False, None, 1, "false", "true"])
async def test_live_permission_must_be_boolean_true(tmp_path, live):
    db = await _db(tmp_path)
    exchange = Exchange()
    exchange.place_order = AsyncMock(side_effect=lambda **request: ack(request))
    assert not await submit(db, exchange, live=live)
    assert (await _row(db))[2] is None
    exchange.place_order.assert_not_awaited()


@pytest.mark.parametrize("fields", [
    {"order_id": ""}, {"client_order_id": "other"}, {"ticker": "OTHER"},
    {"action": "buy", "side": "yes"}, {"fill_count": "12.00"},
    {"fill_count": "2.00", "remaining_count": "9.00"},
    {"fill_count": "1.01", "fill_count_fp": "0.01"},
    {"remaining_count": False}, {"fill_count": True},
])
async def test_ambiguous_reply_keeps_the_claim_and_cannot_reach_fill_booking(tmp_path, fields):
    db = await _db(tmp_path)
    exchange = Exchange()
    exchange.place_order = AsyncMock(side_effect=lambda **request: ack(request, **fields))
    out = {}
    assert not await submit(db, exchange, out=out)
    assert out == {} and (await _row(db))[2].startswith(PENDING_EXIT_PREFIX)
    assert not await submit(db, exchange)
    exchange.place_order.assert_awaited_once()
    assert not await db.get_all_trade_logs()


async def test_direct_fill_booking_is_atomic_and_idempotent(tmp_path):
    db = await _db(tmp_path)
    position, = await db.get_open_live_positions()
    exchange = Exchange()
    exchange.place_order = AsyncMock(side_effect=lambda **request: ack(
        request, fill_count="10.00", remaining_count="0.00"
    ))
    out = {}
    assert await submit(db, exchange, position, out)
    stale = replace(position)
    assert await reconcile_exit_fill(position, out, True, 0.60, db, "test") == "filled"
    assert await reconcile_exit_fill(stale, out, True, 0.60, db, "test") == "none"
    assert (await _row(db))[:4] == ("closed", 10, None, None)
    assert len(await db.get_all_trade_logs()) == 1


async def test_duplicate_late_fill_read_does_not_log_twice(tmp_path):
    db = await _db(tmp_path, "real-1")
    position, = await db.get_open_live_positions()
    exchange = Exchange()
    exchange.get_order = AsyncMock(return_value=_get_order(4, "resting"))
    a, b = await asyncio.gather(*(
        reconcile_resting_exit(replace(position), exchange, db) for _ in range(2)
    ))
    assert sorted([a, b]) == ["shrunk", "unchanged"]
    assert (await _row(db))[:4] == ("open", 6, "real-1", 4.0)
    assert len(await db.get_all_trade_logs()) == 1


@pytest.mark.parametrize("operation", [
    "INSERT ON trade_logs", "UPDATE OF quantity ON positions",
])
async def test_skipped_write_after_acceptance_cannot_split_accounting(tmp_path, operation):
    db = await _db(tmp_path)
    async with aiosqlite.connect(db.db_path) as conn:
        await conn.execute(f"""
           CREATE TRIGGER ignored BEFORE {operation}
           BEGIN SELECT RAISE(IGNORE); END
        """)
        await conn.commit()
    exchange = Exchange()
    exchange.place_order = AsyncMock(side_effect=lambda **request: ack(
        request, fill_count="4.00", remaining_count="6.00"
    ))
    assert not await submit(db, exchange)
    row = await _row(db)
    assert row[:2] == ("open", 10) and row[2].startswith(PENDING_EXIT_PREFIX)
    assert not await db.get_all_trade_logs()
    assert not await submit(db, exchange)
    exchange.place_order.assert_awaited_once()


@pytest.mark.parametrize("side,average", [("YES", "0.654300"), ("NO", "0.345700")])
async def test_direct_sale_uses_average_in_price_of_held_side(tmp_path, side, average):
    db = await _db(tmp_path)
    async with aiosqlite.connect(db.db_path) as conn:
        await conn.execute("UPDATE positions SET side = ?", (side,))
        await conn.commit()
    exchange = Exchange()
    exchange.place_order = AsyncMock(side_effect=lambda **request: ack(
        request, fill_count="10.00", remaining_count="0.00", average_fill_price=average,
    ))
    with localcontext() as ctx:
        ctx.prec = 2
        assert await submit(db, exchange)
    trade, = await db.get_all_trade_logs()
    assert trade.side == side and trade.exit_price == pytest.approx(0.6543)


@pytest.mark.parametrize("outer,inner", [
    ({"average_fill_price": "0.75"}, {"average_fill_price": "0.61"}),
    ({"average_fill_price": "0.30"}, {}),
    ({}, {"average_fill_price": "0.59999"}),
    ({}, {"time_in_force": "immediate_or_cancel", "remaining_count": "1.00",
          "fill_count": "9.00"}),
    ({}, {"status": "resting"}),
    ({}, {"initial_count_fp": "9.00"}),
])
async def test_inconsistent_fill_evidence_blocks_booking(tmp_path, outer, inner):
    db = await _db(tmp_path)
    exchange = Exchange()

    def confirm(**request):
        fields = {"fill_count": "10.00", "remaining_count": "0.00", **inner}
        return {**ack(request, **fields), **outer}

    exchange.place_order = AsyncMock(side_effect=confirm)
    assert not await submit(db, exchange)
    assert (await _row(db))[2].startswith(PENDING_EXIT_PREFIX)
    assert not await db.get_all_trade_logs()
    exchange.place_order.assert_awaited_once()


@pytest.mark.parametrize("cause", ["halt", "balance"])
async def test_local_refusal_releases_the_claim_so_the_next_exit_is_sent(tmp_path, monkeypatch, cause):
    """The real client refuses before any POST, so no order exists to reconcile."""
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path))
    posts, refuse = [], True

    async def fake(method, path, params=None, json_data=None, **kwargs):
        if method == "POST":
            posts.append(json_data)
            return {"order_id": "fixture-1", "client_order_id": json_data["client_order_id"],
                    "fill_count": "0.00", "remaining_count": "10.00", "ts_ms": 1000}
        if path.endswith("/balance"):
            if refuse and cause == "balance":
                raise KalshiAPIError("API request failed after 5 retries")
            return {"balance": 100_000, "portfolio_value": 0}
        if path.endswith("/orders"):
            return {"orders": [], "cursor": ""}
        return {"market_positions": [{"ticker": "UX-1", "position_fp": "10.00"}], "cursor": ""}

    client = KalshiClient.__new__(KalshiClient)
    client._make_authenticated_request = fake
    flag = tmp_path / "TRADING_HALTED"
    if cause == "halt":
        flag.write_text("operator stop")
    db = await _db(tmp_path)
    assert not await submit(db, client)
    assert not posts
    assert (await _row(db))[2:4] == (None, None)
    refuse = False
    flag.unlink(missing_ok=True)
    assert await submit(db, client)
    assert len(posts) == 1
    assert (await _row(db))[2] == "fixture-1"


@pytest.mark.parametrize("error", [
    KalshiOrderOutcomeUnknown("unknown"), KalshiAPIError("retries exhausted"),
    *(KalshiAPIError("x", status_code=code) for code in (409, 429, 500, 503)),
])
async def test_ambiguous_errors_keep_the_exit_claim(tmp_path, error):
    db = await _db(tmp_path)
    exchange = Exchange(place_error=error)
    assert not await submit(db, exchange)
    assert (await _row(db))[2] == PENDING_EXIT_PREFIX + exchange.sent[0]["client_order_id"]
