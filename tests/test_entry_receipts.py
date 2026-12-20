"""Only local SQLite and a recording fake. No account or network access."""

import asyncio
import sqlite3
from dataclasses import replace
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError, KalshiOrderOutcomeUnknown
from kalshi_toolbox.jobs.execute import execute_position, reconcile_stale_failed_rows
from kalshi_toolbox.utils.database import DatabaseManager, Position
from kalshi_toolbox.utils.entry_receipts import EntryReceipt
from kalshi_toolbox.utils.market_quote import MarketQuote
from tests.market_fixtures import active_market, bid_book


def order(**changes):
    return {
        "order_id": "exchange-id",
        "fill_count": "10.00",
        "remaining_count": "0.00",
        "average_fill_price": "0.531125",
        "average_fee_paid": "0.017423",
        **changes,
    }


def planned():
    return Position(
        market_id="DEMO",
        side="YES",
        quantity=10,
        entry_price=0.55,
        timestamp=datetime.now() - timedelta(hours=1),
    )


@pytest.fixture
async def account(tmp_path):
    db = DatabaseManager(str(tmp_path / "entries.db"))
    await db.initialize()
    pos = planned()
    pos.id = await db.add_position(pos)
    client = AsyncMock()
    client.get_balance.return_value = {"balance_dollars": "100.00"}
    market = active_market("DEMO", bid="0.5300", ask="0.5400")
    client.get_market.return_value = {"market": market}
    client.get_orderbook.return_value = bid_book(market)
    client.get_positions.return_value = {"cursor": "", "market_positions": []}
    client.get_orders.return_value = {"cursor": "", "orders": []}
    client.place_order.return_value = {"order": order()}
    return db, pos, client


@pytest.mark.parametrize("invalid", ["false", 0, 1, object(), None])
async def test_invalid_mode_skips_before_any_client_or_database_call(account, invalid):
    db, position, client = account
    assert not await execute_position(position, invalid, db, client)
    assert not client.mock_calls
    with sqlite3.connect(db.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM entry_receipts").fetchone() == (0,)
        assert conn.execute("SELECT live FROM positions").fetchone() == (0,)


def receipt(db):
    with sqlite3.connect(db.db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM entry_receipts").fetchall()
    assert len(rows) == 1
    return dict(rows[0])


async def test_two_workers_cannot_submit_the_same_intent_twice(account):
    db, pos, client = account

    async def accepted(**kwargs):
        row = receipt(db)
        assert row["state"] == "pending"
        assert row["client_order_id"] == kwargs["client_order_id"]
        return order(client_order_id=kwargs["client_order_id"])

    client.place_order.side_effect = accepted
    results = await asyncio.gather(
        execute_position(pos, True, db, client),
        execute_position(replace(pos), True, DatabaseManager(db.db_path), client),
    )
    assert sorted(results) == [False, True]
    client.place_order.assert_awaited_once()
    row = receipt(db)
    assert row["state"] == "filled"
    assert row["limit_cents"] == 54
    assert row["average_price"] == "0.531125" and row["average_fee"] == "0.017423"
    assert not await db.void_stale_entry(pos.id)


async def test_concurrent_add_is_one_open_row(tmp_path):
    db = DatabaseManager(str(tmp_path / "race.db"))
    await db.initialize()
    ids = await asyncio.gather(*(db.add_position(planned()) for _ in range(8)))
    assert sum(i is not None for i in ids) == 1


@pytest.mark.parametrize(
    ("side", "yes", "expected"), [("YES", "0.53", 0.53), ("NO", "0.5441", 0.4559)]
)
async def test_partial_ioc_uses_received_quantity_and_side_price(account, side, yes, expected):
    db, pos, client = account
    if side == "NO":
        # Release the fixture's unsubmitted YES proposal before testing NO alone.
        assert await db.void_stale_entry(pos.id)
        pos = replace(pos, side=side, id=None)
        pos.id = await db.add_position(pos)
    client.place_order.return_value = order(fill_count="3.25", average_fill_price=yes)
    assert await execute_position(pos, True, db, client)
    row = receipt(db)
    sent = client.place_order.await_args.kwargs
    quote = sent["guarded_quote"]
    assert type(quote) is MarketQuote and quote.ticker == "DEMO" and quote.current()
    assert sent[side.lower() + "_price"] == (54 if side == "YES" else 47)
    assert row["state"] == "partial" and row["requested_count"] == 10
    assert row["fill_count"] == "3.25"
    saved = await db.get_position_by_market_and_side("DEMO", side)
    assert saved.live and saved.quantity == pos.quantity == 3.25
    assert saved.entry_price == pos.entry_price == expected
    assert not await execute_position(pos, True, db, client)
    client.place_order.assert_awaited_once()


@pytest.mark.parametrize(
    "reply",
    [
        None,
        {},
        {"order": None},
        {"order_id": "only-an-id"},
        order(order_id=" "),
        order(client_order_id="different"),
        order(remaining_count="1.00"),
        order(fill_count="-1.00"),
        order(fill_count="12.00"),
        order(fill_count="0.001"),
        order(fill_count=True),
        order(fill_count="0.00"),
        order(average_fill_price=None),
        order(average_fill_price="0.540001"),
        order(average_fill_price="NaN"),
        order(average_fee_paid="-0.04"),
        order(recovered_by_client_order_id=True),
        order(exchange_index=1),
        order(subaccount=True),
        order(ticker="DIFFERENT"),
        order(side="ask"),
        order(book_side="ask", outcome_side="no"),
        order(yes_price_dollars="0.5500"),
        order(price="0.53"),
        order(remaining_count_fp="0.25"),
        order(fill_count_fp="9.99"),
        order(status="resting"),
        order(time_in_force="good_till_canceled"),
        order(reduce_only_ioc=True),
        order(fill_count=10),
        {"order": order(), "average_fill_price": "0.50"},
        {"order": order(), "error": {"message": "sensitive fixture"}},
        KalshiOrderOutcomeUnknown("private"),
        TimeoutError("private"),
        KalshiAPIError("conflict", status_code=409),
    ],
)
async def test_uncertain_result_survives_stale_cleanup_and_restart(account, reply):
    db, pos, client = account
    if isinstance(reply, Exception):
        client.place_order.side_effect = reply
    else:
        client.place_order.return_value = reply
    assert not await execute_position(pos, True, db, client)
    assert receipt(db)["state"] == "review"
    other = DatabaseManager(db.db_path)
    await other.initialize()
    assert await reconcile_stale_failed_rows(other, client) == 0
    assert not (await other.get_position_by_market_id("DEMO")).live
    assert not await execute_position(pos, True, other, client)
    assert await other.add_position(planned()) is None
    client.place_order.assert_awaited_once()


async def test_fill_and_receipt_rollback_together_on_write_error(account):
    db, pos, client = account
    with sqlite3.connect(db.db_path) as conn:
        conn.execute(
            """CREATE TRIGGER fail_entry BEFORE UPDATE OF live ON positions
                        BEGIN SELECT RAISE(ABORT, 'write failed'); END"""
        )
    assert not await execute_position(pos, True, db, client)
    assert receipt(db)["state"] == "pending"
    assert not (await db.get_position_by_market_id("DEMO")).live
    assert not await execute_position(pos, True, db, client)
    assert not await db.void_stale_entry(pos.id)
    client.place_order.assert_awaited_once()


async def test_interrupted_request_does_not_release_the_claim(account):
    db, pos, client = account
    client.place_order.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await execute_position(pos, True, db, client)
    assert receipt(db)["state"] == "pending"
    assert await reconcile_stale_failed_rows(db, client) == 0
    assert not await execute_position(pos, True, db, client)
    client.place_order.assert_awaited_once()


@pytest.mark.parametrize("state", ["rejected", "unfilled"])
async def test_definitive_nonfill_can_only_be_voided_after_flat_check(account, state):
    db, pos, client = account
    if state == "rejected":
        client.place_order.side_effect = KalshiAPIError("bad request", status_code=400)
    else:
        client.place_order.return_value = {
            "order_id": "id",
            "fill_count": "0.00",
            "remaining_count": "0.00",
        }
    assert not await execute_position(pos, True, db, client)
    assert receipt(db)["state"] == state
    client.get_positions.side_effect = [
        {"market_positions": [], "cursor": "next"},
        {"cursor": "", "market_positions": [{"ticker": "DEMO", "position_fp": "1.00"}]},
        {"cursor": "", "market_positions": []},
    ]
    assert not await reconcile_stale_failed_rows(db, client)
    assert await reconcile_stale_failed_rows(db, client) == 1
    assert await db.add_position(planned()) != pos.id
    assert receipt(db)["position_id"] == pos.id


@pytest.mark.parametrize(
    "change",
    [
        {"status": "closed"},
        {"status": None},
        {"ticker": "OTHER"},
        {"yes_ask_dollars": "0.56"},
        {"yes_ask_dollars": "0.535"},
        {"yes_ask_dollars": "nan"},
    ],
)
async def test_invalid_refresh_does_not_submit(account, change):
    db, pos, client = account
    client.get_market.return_value["market"].update(change)
    assert not await execute_position(pos, True, db, client)
    client.place_order.assert_not_awaited()


async def test_order_precondition_must_be_durable(account):
    db, pos, client = account
    assert not await execute_position(replace(pos, quantity=9), True, db, client)
    db.begin_entry = AsyncMock(side_effect=OSError("unwritable"))
    assert not await execute_position(pos, True, db, client)
    client.place_order.assert_not_awaited()


async def test_only_a_pending_claim_with_matching_id_can_finish(account):
    db, pos, _ = account
    assert await db.begin_entry(pos, "first", 54)
    with pytest.raises(RuntimeError):
        await db.finish_entry(pos.id, "second", EntryReceipt("rejected"))
    assert receipt(db)["state"] == "pending"
    await db.finish_entry(pos.id, "first", EntryReceipt("review", "exchange-id"))
    with pytest.raises(RuntimeError):
        await db.finish_entry(pos.id, "first", EntryReceipt("rejected"))
    assert receipt(db)["order_id"] == "exchange-id"


async def test_changed_depth_at_the_same_price_blocks_the_entry(account):
    db, pos, client = account
    client.get_orderbook.return_value["orderbook_fp"]["no_dollars"][0][1] = "20.24"
    assert not await execute_position(pos, True, db, client)
    client.get_orderbook.assert_awaited_once_with("DEMO", depth=1)
    client.place_order.assert_not_awaited()
    with sqlite3.connect(db.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM entry_receipts").fetchone() == (0,)


@pytest.mark.parametrize("stage", ["balance", "claim"])
async def test_expired_refresh_through_the_entry_claim_never_sends(account, monkeypatch, stage):
    db, pos, client = account
    begin = db.begin_entry

    def expire():
        monkeypatch.setattr(MarketQuote, "current", lambda self: False)

    async def balance():
        if stage == "balance":
            expire()
        return {"balance": 10000}

    async def claim(*args):
        result = await begin(*args)
        if stage == "claim":
            expire()
        return result

    client.get_balance.side_effect = balance
    db.begin_entry = AsyncMock(side_effect=claim)
    assert not await execute_position(pos, True, db, client)
    client.place_order.assert_not_awaited()
    if stage == "balance":
        db.begin_entry.assert_not_awaited()
    else:
        assert receipt(db)["state"] == "rejected"
        assert not (await db.get_position_by_market_and_side("DEMO", "YES")).live


@pytest.mark.parametrize(
    "change",
    [
        {"market_ticker": "WRONG"},
        {"event_ticker": ""},
        {"ticker": None},
        {"status": "open"},
        {"market_type": "scalar"},
        {"notional_value_dollars": "10.00"},
        {"close_time": "2001-01-01T00:00:00Z"},
        {"quote_time": "2001-01-01T00:00:00Z"},
        {"mve_collection_ticker": "COLLECTION"},
        {"yes_ask": 53},
        {"no_bid_size_fp": "20.00"},
        {"yes_ask_size_fp": "9.99"},
        {"yes_ask_size_fp": "0.00"},
        {"yes_ask_dollars": "0.5301", "no_bid_dollars": "0.4699"},
        {"yes_ask_dollars": "0.5600", "no_bid_dollars": "0.4400"},
    ],
)
async def test_only_matching_whole_cent_asks_with_enough_size_are_eligible(account, change):
    db, pos, client = account
    market = client.get_market.return_value["market"]
    market.update(change)
    client.get_orderbook.return_value = bid_book(market)
    assert not await execute_position(pos, True, db, client)
    client.get_balance.assert_not_awaited()
    client.place_order.assert_not_awaited()


@pytest.mark.parametrize("reply", [None, 1, "pending", {}, {"ok": True}])
async def test_only_explicit_claim_success_allows_submission(account, reply):
    db, pos, client = account
    db.begin_entry = AsyncMock(return_value=reply)
    assert not await execute_position(pos, True, db, client)
    db.begin_entry.assert_awaited_once()
    client.place_order.assert_not_awaited()


async def test_do_not_assume_a_missing_ticker_is_the_requested_one(account):
    db, pos, client = account
    del client.get_market.return_value["market"]["ticker"]
    assert not await execute_position(pos, True, db, client)
    client.get_orderbook.assert_not_called()
    client.place_order.assert_not_called()
