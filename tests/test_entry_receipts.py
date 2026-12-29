"""Directional entry evidence, exercised only with a recording fake and temporary SQLite."""
import asyncio
from dataclasses import replace
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import aiosqlite
import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError, KalshiOrderNotSent, KalshiOrderOutcomeUnknown
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.config.trading_mode import entry_mode, trading_scope
from kalshi_toolbox.jobs.execute import execute_position, process_candidate, reconcile_stale_failed_rows
from kalshi_toolbox.utils.database import DatabaseManager, Market, Position


@pytest.fixture
async def db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.trading, "live_trading_enabled", True)
    monkeypatch.setattr(settings.trading, "paper_trading_mode", False)
    manager = DatabaseManager(str(tmp_path / "test.db"))
    await manager.initialize()
    return manager


def proposal(side="YES", ticker="SAMPLE-A"):
    return Position(ticker, side, 0.42, 4, datetime.now())


def response(request, **changes):
    fields = dict(
        order_id="order-one", client_order_id=request["client_order_id"],
        fill_count="4.00", remaining_count="0.00", ts_ms=1700000000000,
        average_fill_price="0.4100" if request["side"] == "yes" else "0.5900",
        average_fee_paid="0.0175",
    )
    fields.update(changes)
    return {"order": fields, **fields}


class Exchange:
    def __init__(self, reply=response, *, balance=10000, ask="0.4200", side="YES"):
        market = dict(status="active", ticker="SAMPLE-A")
        other = "no" if side == "YES" else "yes"
        market[f"{side.lower()}_ask_dollars"] = ask
        market[f"{side.lower()}_bid_dollars"] = "0.4000"
        market[f"{other}_ask_dollars"] = "0.6000"
        market[f"{other}_bid_dollars"] = "0.5800"
        self.get_market = AsyncMock(return_value={"market": market})
        self.get_balance = AsyncMock(return_value={"balance": balance})
        self.get_positions = AsyncMock(return_value={"market_positions": [], "cursor": ""})
        self.get_orders = AsyncMock(return_value={"orders": [], "cursor": ""})
        self.place_order = AsyncMock(side_effect=lambda **args: reply(args))
        self.cancel_order = AsyncMock(side_effect=AssertionError("unexpected cancel"))


async def ledger(db):
    async with aiosqlite.connect(db.db_path) as conn:
        return await conn.execute_fetchall(
            "SELECT state, fill_count, average_price, average_fee, client_order_id, limit_cents "
            "FROM entry_receipts ORDER BY position_id"
        )


async def test_order_id_does_not_prove_a_fill(db):
    exchange = Exchange(lambda _: {"order": {"order_id": "id-alone"}})
    candidate = proposal()
    assert not await process_candidate(candidate, True, db, exchange)
    assert not await db.get_open_live_positions()
    assert (await ledger(db))[0][0] == "review"
    exchange.place_order.assert_awaited_once()
    exchange.cancel_order.assert_not_awaited()


@pytest.mark.parametrize("side", ["YES", "NO"])
@pytest.mark.parametrize("count,state", [("4.00", "filled"), ("2.00", "partial"), ("0.25", "partial")])
async def test_only_the_exchange_fill_and_held_leg_price_become_inventory(db, side, count, state):
    exchange = Exchange(lambda request: response(request, fill_count=count), side=side)
    candidate = proposal(side)
    assert await process_candidate(candidate, True, db, exchange)
    exchange.place_order.assert_awaited_once()
    order = exchange.place_order.await_args.kwargs
    assert order["type_"] == "market" and order[f"{side.lower()}_price"] == 42
    assert order["count"] == 4
    inventory, = await db.get_open_live_positions()
    assert (inventory.quantity, inventory.entry_price) == (float(count), 0.41)
    assert (candidate.quantity, candidate.entry_price, candidate.live) == (float(count), 0.41, True)
    assert await ledger(db) == [(state, count, "0.4100", "0.0175", order["client_order_id"], 42)]
    assert not await execute_position(candidate, True, db, exchange)
    exchange.place_order.assert_awaited_once()
    exchange.cancel_order.assert_not_awaited()


async def test_zero_fill_closes_only_the_reservation(db):
    def no_fill(request):
        return dict(order_id="no-fill", ts_ms=1700000000000, fill_count="0.00",
                    remaining_count="0.00", client_order_id=request["client_order_id"])

    exchange = Exchange(no_fill)
    assert not await process_candidate(proposal(), True, db, exchange)
    assert not await db.get_open_positions()
    assert (await ledger(db))[0][:4] == ("unfilled", "0.00", None, None)
    exchange.place_order.assert_awaited_once()
    exchange.cancel_order.assert_not_awaited()


async def test_interrupted_request_keeps_claim_across_restart_and_flat_snapshot(db):
    exchange = Exchange()
    inside = asyncio.Event()

    async def interrupted(**args):
        record, = await ledger(db)
        assert record[0] == "pending" and record[4] == args["client_order_id"]
        inside.set()
        await asyncio.Event().wait()

    exchange.place_order.side_effect = interrupted
    first = replace(proposal(), timestamp=datetime.now() - timedelta(hours=1))
    task = asyncio.create_task(process_candidate(first, True, db, exchange))
    try:
        await asyncio.wait_for(inside.wait(), timeout=3)
        assert not await process_candidate(proposal(ticker="SAMPLE-B"), True, db, exchange)
        assert not await process_candidate(proposal(side="NO"), True, db, exchange)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    reopened = DatabaseManager(db.db_path)
    await reopened.initialize()
    assert not await process_candidate(proposal(), True, reopened, exchange)
    assert not await execute_position(first, True, reopened, exchange)
    assert await reconcile_stale_failed_rows(reopened, exchange) == 0
    assert (await ledger(reopened))[0][0] == "pending"
    assert await reopened.is_position_opening_for_market(first.market_id)
    assert not await reopened.get_open_live_positions()
    exchange.place_order.assert_awaited_once()
    exchange.cancel_order.assert_not_awaited()


@pytest.mark.parametrize("fields", [
    {"order_id": ""}, {"order_id": "../other"}, {"ts_ms": False}, {"ts_ms": -2},
    {"client_order_id": "another"}, {"fill_count": "4.01"}, {"fill_count": "-1"},
    {"fill_count": "0.00"}, {"remaining_count": "1.00"}, {"remaining_count": None},
    {"fill_count": 4}, {"fill_count": True}, {"fill_count": "0.001"},
    {"average_fill_price": None}, {"average_fill_price": "0.4201"},
    {"average_fill_price": "0.0000"}, {"average_fee_paid": "-0.1"},
    {"status": "resting"}, {"error": None}, {"recovered_by_client_order_id": True},
    {"fill_count_fp": "1.00"}, {"ticker": "wrong"}, {"order": None},
])
async def test_unverified_receipt_preserves_the_hold_and_blocks_reentry(db, fields):
    exchange = Exchange(lambda request: response(request, **fields))
    assert not await process_candidate(proposal(), True, db, exchange)
    assert not await db.get_open_live_positions()
    assert await db.is_position_opening_for_market("SAMPLE-A")
    assert (await ledger(db))[0][0] == "review"
    assert not await process_candidate(proposal(), True, db, exchange)
    exchange.place_order.assert_awaited_once()
    exchange.cancel_order.assert_not_awaited()


@pytest.mark.parametrize("override", [
    {"remaining_count": "1.00"}, {"client_order_id": "another"}, {"order_id": "other"},
    {"average_fee_paid": "0.05"}, {"average_fill_price": "0.73"}, {"error": None},
])
async def test_conflicting_outer_reply_cannot_promote_inventory(db, override):
    exchange = Exchange(lambda request: {**response(request), **override})
    assert not await process_candidate(proposal(), True, db, exchange)
    assert not await db.get_open_live_positions()
    assert (await ledger(db))[0][0] == "review"


@pytest.mark.parametrize("key", ["missing", "wrong", "conflicting", "error"])
async def test_dispatch_requires_the_requested_ticker_and_consistent_reply(db, key):
    exchange = Exchange()
    data = exchange.get_market.return_value
    if key == "missing":
        del data["market"]["ticker"]
    elif key == "wrong":
        data["market"]["ticker"] = "ANOTHER"
    elif key == "conflicting":
        data["ticker"] = "ANOTHER"
    else:
        data["success"] = False
    assert not await process_candidate(proposal(), True, db, exchange)
    exchange.place_order.assert_not_awaited()
    assert not await ledger(db)


@pytest.mark.parametrize("data", [
    {"ask": "0.4201"}, {"ask": "0.4300"}, {"ask": True}, {"ask": "NaN"},
    {"balance": 168}, {"balance": 174}, {"balance": 500.1}, {"balance": True},
])
async def test_quote_and_cost_guards_run_before_claim(db, data):
    exchange = Exchange(**data)
    assert not await process_candidate(proposal(), True, db, exchange)
    exchange.place_order.assert_not_awaited()
    exchange.cancel_order.assert_not_awaited()
    assert not await ledger(db)
    assert not await db.get_open_live_positions()


@pytest.mark.parametrize("field,rows", [
    ("market_positions", [{"ticker": "SAMPLE-A", "position_fp": "1.00"}]),
    ("market_positions", [{"ticker": "SAMPLE-A", "position_fp": "-0.25"}]),
    ("market_positions", [{"ticker": "SAMPLE-A", "position_fp": "0.00"}]),
    ("market_positions", [{"ticker": "SAMPLE-A"}]),
    ("market_positions", [{"ticker": "OTHER", "position_fp": "0.00"}]),
    ("orders", [{"ticker": "SAMPLE-A", "outcome_side": "yes"}]),
    ("orders", [{"ticker": "SAMPLE-A", "outcome_side": "no"}]),
    ("orders", [None]), ("orders", None),
])
async def test_any_existing_or_unknown_activity_prevents_a_new_entry(db, field, rows):
    exchange = Exchange()
    read = exchange.get_positions if field == "market_positions" else exchange.get_orders
    read.return_value = {field: rows, "cursor": ""}
    assert not await process_candidate(proposal(), True, db, exchange)
    assert not await db.get_open_positions()
    assert not await ledger(db)
    exchange.place_order.assert_not_awaited()
    exchange.cancel_order.assert_not_awaited()


@pytest.mark.parametrize("page", [
    {"orders": []}, {"orders": [], "cursor": None},
    {"orders": [], "cursor": "next"}, {"orders": [], "cursor": "", "error": "fixture"},
])
async def test_uncertain_resting_page_prevents_a_new_entry(db, page):
    exchange = Exchange()
    exchange.get_orders.return_value = page
    assert not await process_candidate(proposal(), True, db, exchange)
    exchange.place_order.assert_not_awaited()
    assert not await ledger(db)


async def test_manual_activity_during_evaluation_stops_at_the_second_read(db):
    exchange = Exchange()
    exchange.get_positions.side_effect = [
        {"market_positions": [], "cursor": ""},
        {"market_positions": [{"ticker": "SAMPLE-A", "position_fp": "2.00"}], "cursor": ""},
    ]
    assert not await process_candidate(proposal(), True, db, exchange)
    assert exchange.get_positions.await_count == 2
    exchange.place_order.assert_not_awaited()
    exchange.cancel_order.assert_not_awaited()
    assert not await ledger(db)
    assert not await db.get_open_live_positions()


@pytest.mark.parametrize("phase", ["quote", "reply"])
@pytest.mark.parametrize("label,reason", [
    ("manual_sync", None),
    (None, "Synced from Kalshi"),
    ("changed-strategy", "changed input"),
])
async def test_changed_ownership_during_entry_is_never_adopted(db, phase, label, reason):
    exchange = Exchange()
    candidate = proposal()
    candidate.strategy = "example"
    candidate.rationale = "example decision"

    async def change_owner():
        async with aiosqlite.connect(db.db_path) as conn:
            await conn.execute(
                "UPDATE positions SET strategy = ?, rationale = ? WHERE id = ?",
                (label, reason, candidate.id),
            )
            await conn.commit()

    async def during_quote(*args, **kwargs):
        await change_owner()
        return {"balance": 10000}

    async def during_reply(**request):
        await change_owner()
        return response(request)

    if phase == "quote":
        exchange.get_balance.side_effect = during_quote
    else:
        exchange.place_order.side_effect = during_reply
    assert not await process_candidate(candidate, True, db, exchange)
    assert not await db.get_open_live_positions()
    if phase == "quote":
        exchange.place_order.assert_not_awaited()
        assert await ledger(db) == []
    else:
        exchange.place_order.assert_awaited_once()
        assert (await ledger(db))[0][0] == "pending"
    exchange.cancel_order.assert_not_awaited()


async def test_manual_row_cannot_be_claimed_directly_or_via_a_stale_copy(db):
    candidate = replace(proposal(), strategy="MANUAL")
    candidate.id = await db.add_position(candidate)
    assert not await db.begin_entry(candidate, "manual", 42)
    assert not await db.begin_entry(replace(candidate, strategy=None), "stale", 42)
    assert await ledger(db) == []


async def test_opposite_closed_row_with_an_exit_prevents_claim(db):
    candidate = proposal()
    candidate.id = await db.add_position(candidate)
    saved = replace(proposal("NO"), status="closed", live=True)
    other = await db.add_position(saved)
    await db.set_exit_order(other, "still-unresolved", 0)
    assert not await db.begin_entry(candidate, "new-order", 42)
    assert await ledger(db) == []


@pytest.mark.parametrize("phase", ["before", "during", "initiated"])
async def test_cleanup_skips_reassigned_or_claimed_entries(db, phase):
    old = replace(
        proposal(), timestamp=datetime.now() - timedelta(hours=1),
        strategy="manual_sync" if phase == "before" else "example",
    )
    old.id = await db.add_position(old)
    exchange = Exchange()

    async def flat(**kwargs):
        if phase == "during":
            async with aiosqlite.connect(db.db_path) as conn:
                await conn.execute("UPDATE positions SET strategy = 'manual_sync' WHERE id = ?", (old.id,))
                await conn.commit()
        if phase == "initiated":
            assert await db.begin_entry(old, "order", 42)
        return {"orders": [], "cursor": ""}

    exchange.get_orders.side_effect = flat
    assert await reconcile_stale_failed_rows(db, exchange) == 0
    if phase == "before":
        exchange.get_positions.assert_not_awaited()
    if phase == "initiated":
        assert (await ledger(db))[0][0] == "pending"
    else:
        row, = await db.get_open_non_live_positions()
        assert row.strategy == "manual_sync"
    exchange.place_order.assert_not_awaited()
    exchange.cancel_order.assert_not_awaited()


async def _statuses(db):
    async with aiosqlite.connect(db.db_path) as conn:
        return ([row[0] for row in await conn.execute_fetchall("SELECT status FROM positions ORDER BY id")],
                [row[0] for row in await conn.execute_fetchall("SELECT has_position FROM markets")])


async def _add_market(db):
    await db.upsert_markets([Market("SAMPLE-A", "t", 0.42, 0.58, 1, 1, "c", "active", datetime.now())])


@pytest.mark.parametrize("error,run_continues", [
    (KalshiOrderNotSent("POSITION_CAP: above cap"), True),
    (KalshiOrderNotSent("RISK_HALT: MANUAL_HALT: stop"), False),
    (KalshiOrderNotSent("RISK_GATE_UNAVAILABLE: balance"), False),
    *((KalshiAPIError(f"HTTP {code}", status_code=code), code not in (401, 403))
      for code in (400, 401, 403, 404, 422)),
])
async def test_definite_refusal_frees_the_reservation(db, error, run_continues):
    await _add_market(db)
    exchange = Exchange()
    exchange.place_order.side_effect = error
    with trading_scope(True):
        assert await process_candidate(proposal(), True, db, exchange) is False
        assert (entry_mode() is True) is run_continues
    assert [row[0] for row in await ledger(db)] == ["rejected"]
    assert await _statuses(db) == (["voided"], [0])
    # A later run can buy again, in this market or in another one.
    exchange.place_order.side_effect = lambda **args: response(args)
    assert await process_candidate(proposal(), True, db, exchange)
    assert [row[0] for row in await ledger(db)] == ["rejected", "filled"]


@pytest.mark.parametrize("error", [
    KalshiOrderOutcomeUnknown("unknown"), KalshiAPIError("retries exhausted"), RuntimeError("bug"),
    asyncio.TimeoutError(), *(KalshiAPIError("x", status_code=code) for code in (409, 429, 500, 503)),
])
async def test_ambiguous_entry_error_keeps_the_hold(db, error):
    await _add_market(db)
    exchange = Exchange()
    exchange.place_order.side_effect = error
    with trading_scope(True):
        assert await process_candidate(proposal(), True, db, exchange) is False
        assert entry_mode() is None
    assert [row[0] for row in await ledger(db)] == ["review"]
    assert await _statuses(db) == (["pending"], [1])
    assert await process_candidate(proposal(), True, db, exchange) is None
    exchange.place_order.assert_awaited_once()


@pytest.mark.parametrize("change", [
    "UPDATE positions SET strategy = 'manual_sync'", "UPDATE entry_receipts SET state = 'review'",
    "UPDATE entry_receipts SET client_order_id = 'another'",
])
async def test_refusal_of_a_changed_claim_changes_nothing(db, change):
    await _add_market(db)
    exchange = Exchange()

    async def refused(**args):
        async with aiosqlite.connect(db.db_path) as conn:
            await conn.execute(change)
            await conn.commit()
        raise KalshiOrderNotSent("POSITION_CAP: above cap")

    exchange.place_order.side_effect = refused
    with trading_scope(True):
        assert await process_candidate(proposal(), True, db, exchange) is False
        assert entry_mode() is None
    assert (await ledger(db))[0][0] in ("pending", "review")
    assert await _statuses(db) == (["pending"], [1])


async def test_failed_refusal_write_rolls_back_and_holds(db):
    await _add_market(db)
    async with aiosqlite.connect(db.db_path) as conn:
        await conn.execute("CREATE TRIGGER broken BEFORE UPDATE OF has_position ON markets "
                           "WHEN NEW.has_position = 0 BEGIN SELECT RAISE(ABORT, 'disk'); END")
        await conn.commit()
    exchange = Exchange()
    exchange.place_order.side_effect = KalshiOrderNotSent("POSITION_CAP: above cap")
    with trading_scope(True):
        assert await process_candidate(proposal(), True, db, exchange) is False
        assert entry_mode() is None
    assert [row[0] for row in await ledger(db)] == ["pending"]
    assert await _statuses(db) == (["pending"], [1])
