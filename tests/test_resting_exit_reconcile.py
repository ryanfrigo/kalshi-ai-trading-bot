"""A GTC exit sell that rests and fills in a later cycle is booked by its fill count.

The exit's order id is stored on the position row when it rests; each
run_tracking cycle reads that order (GET /portfolio/orders/{id}) and logs and
closes or shrinks the row by what newly filled. A bad read books nothing; the
id stays stored and is retried every pass (loud error from the third).
Kalshi is faked (no network); the DB is a temp SQLite file.
"""
import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import aiosqlite
import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError
from kalshi_toolbox.jobs.execute import (place_profit_taking_orders, place_sell_limit_order,
                              reconcile_resting_exit)
from kalshi_toolbox.utils.database import DatabaseManager, Position
from tests.test_phantom_exit_callers import FakeKalshi, _logged
from tests.exit_fixtures import legacy_fills


def _order(fill, status, ticker="RX-1", price="0.6000", oid="o1"):
    """GET /portfolio/orders/{order_id} as documented: _fp counts, _dollars prices."""
    return {"order": {"order_id": oid, "ticker": ticker, "status": status,
                      "client_order_id": "legacy", "created_time": "2026-01-01T00:00:00Z",
                      "outcome_side": "no", "book_side": "ask",
                      "initial_count_fp": f"{fill if status == 'executed' else 10:.2f}",
                      "fill_count_fp": f"{fill:.2f}",
                      "remaining_count_fp": f"{10 - fill if status == 'resting' else 0:.2f}",
                      "yes_price_dollars": price, "no_price_dollars": "0.4000"}}


async def _db(tmp_path, quantity=10, exit_order=("o1", 0.0)):
    db = DatabaseManager(db_path=str(tmp_path / "t.db"))
    await db.initialize()
    pos = Position(market_id="RX-1", side="YES", entry_price=0.40, quantity=quantity,
                   timestamp=datetime.now(), rationale="r", live=True, status="open")
    pos.id = await db.add_position(pos)
    if exit_order:
        await db.set_exit_order(pos.id, *exit_order)
    return db


async def _row(db):
    async with aiosqlite.connect(db.db_path) as conn:
        cur = await conn.execute("SELECT status, quantity, exit_order_id, exit_order_filled "
                                 "FROM positions WHERE market_id = 'RX-1'")
        return await cur.fetchone()


def _reconcile(tmp_path, get_order, *, executions=(), **setup):
    async def go():
        db = await _db(tmp_path, **setup)
        client = AsyncMock()
        client.get_order = get_order
        client._make_authenticated_request = legacy_fills(*executions)
        (pos,) = await db.get_open_live_positions()
        result = await reconcile_resting_exit(pos, client, db)
        return result, await _row(db), await db.get_all_trade_logs()
    return asyncio.run(go())


def test_late_full_fill_closes_with_no_settlement_log(tmp_path):
    from kalshi_toolbox.jobs.track import run_tracking
    client = AsyncMock()
    client.get_order = AsyncMock(return_value=_order(10, "executed"))
    client._make_authenticated_request = legacy_fills(10)
    # the market has since settled YES: settlement must not log these contracts again
    client.get_market = AsyncMock(return_value={"market": {"status": "settled", "result": "yes"}})

    async def go():
        db = await _db(tmp_path)
        with patch("kalshi_toolbox.jobs.track.KalshiClient", return_value=client):
            await run_tracking(db_manager=db, live=True)
        return await _row(db), await db.get_all_trade_logs()
    row, logs = asyncio.run(go())
    assert row == ("closed", 10, None, None)
    assert len(logs) == 1
    assert logs[0].quantity == 10 and logs[0].exit_price == pytest.approx(0.60)
    assert logs[0].pnl == pytest.approx(2.0)
    assert [c.args for c in client.get_order.await_args_list] == [("o1",), ("o1",)]


def test_late_partial_fill_shrinks_and_keeps_tracking(tmp_path):
    result, row, logs = _reconcile(tmp_path, AsyncMock(return_value=_order(4, "resting")), executions=(4,))
    assert result == "shrunk"
    assert row == ("open", 6, "o1", 4.0)
    assert len(logs) == 1 and logs[0].quantity == 4


def test_fills_already_recorded_are_not_booked_twice(tmp_path):
    # placement booked 4 of 10 and left 6; the order has now filled all 10
    result, row, logs = _reconcile(tmp_path, AsyncMock(return_value=_order(10, "executed")),
                                   executions=(4, 6), quantity=6, exit_order=("o1", 4.0))
    assert result == "closed" and row[0] == "closed"
    assert len(logs) == 1 and logs[0].quantity == 6


def test_no_new_fill_on_a_resting_order_changes_nothing(tmp_path):
    result, row, logs = _reconcile(tmp_path, AsyncMock(return_value=_order(4, "resting")),
                                   quantity=6, exit_order=("o1", 4.0))
    assert result == "unchanged" and row == ("open", 6, "o1", 4.0) and logs == []


def test_cancelled_exit_clears_the_id_so_a_new_exit_goes_out(tmp_path):
    async def go():
        db = await _db(tmp_path)
        client = FakeKalshi(fill=0)
        client.get_order = AsyncMock(return_value=_order(0, "canceled"))
        client._make_authenticated_request = legacy_fills()
        (pos,) = await db.get_open_live_positions()
        blocked = await place_sell_limit_order(pos, 0.30, db, client, live=True)
        sent_while_tracked = list(client.sent)
        result = await reconcile_resting_exit(pos, client, db)
        (pos,) = await db.get_open_live_positions()
        ok = await place_sell_limit_order(pos, 0.30, db, client, live=True)
        return blocked, sent_while_tracked, result, ok, client.sent, await db.get_all_trade_logs()
    blocked, sent_while_tracked, result, ok, sent, logs = asyncio.run(go())
    assert blocked is False and sent_while_tracked == []
    assert result == "cleared" and logs == []
    assert ok is False and sent == [10]  # Sent but no IOC execution.


@pytest.mark.parametrize("get_order", [
    AsyncMock(side_effect=RuntimeError("HTTP 503")),
    AsyncMock(return_value={}),
    AsyncMock(return_value={"order": {"ticker": "RX-1", "status": "executed"}}),  # no counts
    AsyncMock(return_value=_order(10, "executed", ticker="OTHER-1")),
    AsyncMock(return_value=_order(10, "pending")),
    AsyncMock(return_value=_order(10, "executed", price="junk")),
    AsyncMock(return_value=_order(float("nan"), "executed")),
], ids=["raises", "no-order", "no-fields", "wrong-ticker", "unknown-status", "bad-price",
        "nan-fill"])
def test_unreadable_order_changes_nothing(tmp_path, get_order):
    result, row, logs = _reconcile(tmp_path, get_order)
    assert result == "unchanged"
    assert row == ("open", 10, "o1", 0.0) and logs == []


@pytest.mark.parametrize("override", [
    {"order_id": "different"}, {"subaccount_number": 1}, {"exchange_index": 1},
    {"outcome_side": "yes", "book_side": "bid"}, {"book_side": "bid"},
    {"outcome_side": None}, {"fill_count_fp": True}, {"fill_count_fp": "5.005"},
    {"fill_count_fp": "10.01"}, {"fill_count_fp": "0.00"},
    {"initial_count_fp": "4.00"}, {"remaining_count_fp": "0.01"},
    {"yes_price_dollars": "1.0000"}, {"no_price_dollars": "0.6000"},
])
def test_untrusted_exit_receipt_preserves_position_and_fill_baseline(tmp_path, override):
    reply = _order(5, "executed")
    reply["order"].update(override)
    result, row, logs = _reconcile(tmp_path, AsyncMock(return_value=reply))
    assert result == "unchanged" and row == ("open", 10, "o1", 0.0) and not logs


def test_total_order_fill_above_baseline_plus_quantity_is_not_clipped(tmp_path):
    result, row, logs = _reconcile(tmp_path, AsyncMock(return_value=_order(10.01, "executed")),
                                   quantity=6, exit_order=("o1", 4.0))
    assert result == "unchanged" and row == ("open", 6, "o1", 4.0) and not logs


@pytest.mark.parametrize(("quantity", "status", "expected"), [
    (3, "resting", ("open", 7, "o1", 3.0)),
    (4, "canceled", ("open", 6, None, None)),
    (10, "executed", ("closed", 10, None, None)),
])
def test_two_workers_book_one_receipt_exactly_once(tmp_path, quantity, status, expected):
    async def go():
        first = await _db(tmp_path)
        second = DatabaseManager(db_path=first.db_path)
        (a,), (b,) = await asyncio.gather(first.get_open_live_positions(), second.get_open_live_positions())
        client = AsyncMock()
        client.get_order.return_value = _order(quantity, status)
        client._make_authenticated_request = legacy_fills(quantity)
        results = await asyncio.gather(
            reconcile_resting_exit(a, client, first),
            reconcile_resting_exit(b, client, second),
        )
        return results, await _row(first), await first.get_all_trade_logs()
    results, row, logs = asyncio.run(go())
    assert row == expected and [entry.quantity for entry in logs] == [quantity]
    assert results.count("stale") == 1


@pytest.mark.parametrize("old_reply", [
    _order(0, "canceled"), _order(10, "executed"), _order(1, "resting"),
    RuntimeError("timeout"),
])
def test_a_stale_reader_cannot_clear_or_overwrite_another_exit(tmp_path, old_reply):
    async def go():
        db = await _db(tmp_path)
        (pos,) = await db.get_open_live_positions()
        client = AsyncMock()

        async def changed(oid):
            await db.set_exit_order(pos.id, "replacement", 0.0)
            if isinstance(old_reply, Exception):
                raise old_reply
            return old_reply

        client.get_order.side_effect = changed
        if isinstance(old_reply, dict):
            client._make_authenticated_request = legacy_fills(float(old_reply["order"]["fill_count_fp"]))
        result = await reconcile_resting_exit(pos, client, db)
        return result, await _row(db), await db.get_all_trade_logs()
    result, row, logs = asyncio.run(go())
    assert row == ("open", 10, "replacement", 0.0) and not logs
    assert result == "stale"


def test_partial_bookkeeping_rolls_back_when_trade_log_insert_fails(tmp_path):
    async def go():
        db = await _db(tmp_path)
        (pos,) = await db.get_open_live_positions()
        client = AsyncMock()
        client.get_order.return_value = _order(3, "resting")
        client._make_authenticated_request = legacy_fills(3)
        async with aiosqlite.connect(db.db_path) as conn:
            await conn.execute("""
                CREATE TRIGGER fail_test BEFORE INSERT ON trade_logs
                BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END;
            """)
            await conn.commit()
        with pytest.raises(aiosqlite.IntegrityError):
            await reconcile_resting_exit(pos, client, db)
        return await _row(db), await db.get_all_trade_logs()
    row, logs = asyncio.run(go())
    assert row == ("open", 10, "o1", 0.0) and not logs


def test_unexpected_resting_reply_keeps_pending_id(tmp_path):
    async def go():
        db = await _db(tmp_path, exit_order=None)
        await place_profit_taking_orders(db, FakeKalshi(fill=0, yes_cents=60, ioc=False), live=True)
        return await _row(db)
    status, qty, oid, filled = asyncio.run(go())
    assert (status, qty, filled) == ("open", 10, None) and oid.startswith("coid:")


def test_unexpected_resting_remainder_cannot_shrink_the_position(tmp_path):
    async def go():
        db = await _db(tmp_path, exit_order=None)
        await place_profit_taking_orders(db, FakeKalshi(fill=4, yes_cents=60, ioc=False), live=True)
        return await _row(db)
    status, qty, oid, filled = asyncio.run(go())
    assert (status, qty, filled) == ("open", 10, None) and oid.startswith("coid:")


def test_partly_filled_exit_is_atomic_when_the_id_write_fails(tmp_path):
    """The sold part, the shrink and the stored id land together or not at all."""
    async def go():
        db = await _db(tmp_path, exit_order=None)
        async with aiosqlite.connect(db.db_path) as conn:
            await conn.execute("""
                CREATE TRIGGER fail_id BEFORE UPDATE OF exit_order_id ON positions
                BEGIN SELECT RAISE(ABORT, 'injected'); END
            """)
            await conn.commit()
        try:
            await place_profit_taking_orders(db, FakeKalshi(fill=4, yes_cents=60), live=True)
        except Exception:
            pass  # whether the caller swallows the error is not what this tests
        return await _row(db), await db.get_all_trade_logs()
    row, logs = asyncio.run(go())
    assert row == ("open", 10, None, None) and logs == []


def test_old_db_without_exit_columns_migrates(tmp_path):
    path = str(tmp_path / "old.db")

    async def go():
        async with aiosqlite.connect(path) as conn:  # positions as created before this change
            await conn.execute("""CREATE TABLE positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, market_id TEXT NOT NULL,
                side TEXT NOT NULL, entry_price REAL NOT NULL, quantity INTEGER NOT NULL,
                timestamp TEXT NOT NULL, rationale TEXT, confidence REAL,
                live BOOLEAN NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'open',
                strategy TEXT, stop_loss_price REAL, take_profit_price REAL,
                max_hold_hours INTEGER, target_confidence_change REAL,
                UNIQUE(market_id, side))""")
            await conn.execute("INSERT INTO positions (market_id, side, entry_price, quantity, "
                               "timestamp, live, status) VALUES ('RX-1', 'YES', 0.4, 10, ?, 1, "
                               "'open')", (datetime.now().isoformat(),))
            await conn.commit()
        db = DatabaseManager(db_path=path)
        await db.initialize()
        await db.initialize()  # idempotent
        (pos,) = await db.get_open_live_positions()
        await db.set_exit_order(pos.id, "o9", 0.0)
        return pos, await _row(db)
    pos, row = asyncio.run(go())
    assert pos.exit_order_id is None and pos.quantity == 10
    assert row == ("open", 10, "o9", 0.0)


# --- an id that stays unreadable is dropped after 3 bad reads in a row ---

async def _failures(db):
    async with aiosqlite.connect(db.db_path) as conn:
        cur = await conn.execute("SELECT exit_order_id, exit_order_read_failures "
                                 "FROM positions WHERE market_id = 'RX-1'")
        return await cur.fetchone()


def _cycles(tmp_path, replies):
    """One reconcile per reply (a dict, or an exception to raise); state after each."""
    async def go():
        db = await _db(tmp_path)
        client = FakeKalshi(fill=0)
        client.get_order = AsyncMock(side_effect=replies)
        out = []
        for _ in replies:
            (pos,) = await db.get_open_live_positions()
            out.append((await reconcile_resting_exit(pos, client, db), await _failures(db)))
        (pos,) = await db.get_open_live_positions()
        sent = await place_sell_limit_order(pos, 0.30, db, client, live=True)
        return out, sent, client.sent
    return asyncio.run(go())


BAD_READS = {
    "raises": RuntimeError("HTTP 503"),
    "api-404": KalshiAPIError("HTTP 404 not_found"),  # not special-cased
    "no-fields": {"order": {"ticker": "RX-1", "status": "executed"}},
    "unknown-status": _order(0, "pending"),
}


def test_two_bad_reads_keep_the_id_and_block_a_new_exit(tmp_path):
    out, sent, sent_counts = _cycles(tmp_path, [RuntimeError("x"), _order(0, "pending")])
    assert out == [("unchanged", ("o1", 1)), ("unchanged", ("o1", 2))]
    assert sent is False and sent_counts == []


@pytest.mark.parametrize("bad", BAD_READS.values(), ids=BAD_READS.keys())
def test_bad_reads_never_drop_the_id_or_the_baseline(tmp_path, bad, capsys, caplog):
    # Replaces test_third_bad_read_drops_the_id_and_falls_back_to_the_guard, which pinned
    # the bug: dropping the id let an already-sold exit be booked again as settlement P&L.
    out, sent, sent_counts = _cycles(tmp_path, [RuntimeError("x"), RuntimeError("y"), bad,
                                                bad, bad, bad])
    assert [o[1] for o in out] == [("o1", n) for n in range(1, 7)]
    assert all(o[0] == "unchanged" for o in out)
    alerts = _logged(capsys, caplog)
    assert alerts.count("Late fills remain unbooked. New exits stay blocked.") == 2
    assert "RX-1" not in alerts and "of o1" not in alerts
    assert sent is False and sent_counts == []  # fail closed while the order is unreadable


def test_exit_that_fills_during_unreadable_reads_is_booked_once_readable(tmp_path):
    """10 contracts fill while three reads 503: the id survives and the fill is booked."""
    async def go():
        db = await _db(tmp_path)
        client = FakeKalshi(fill=0)
        client.get_order = AsyncMock(side_effect=[RuntimeError("HTTP 503")] * 3
                                     + [_order(10, "executed")] * 2)
        client._make_authenticated_request = legacy_fills(10)
        results = []
        for _ in range(4):
            (pos,) = await db.get_open_live_positions()
            results.append(await reconcile_resting_exit(pos, client, db))
        return results, await _row(db), await db.get_all_trade_logs()
    results, row, logs = asyncio.run(go())
    assert results == ["unchanged", "unchanged", "unchanged", "closed"]
    assert row == ("closed", 10, None, None)
    assert len(logs) == 1 and logs[0].quantity == 10 and logs[0].pnl == pytest.approx(2.0)


def test_a_good_read_resets_the_count(tmp_path):
    out, sent, _ = _cycles(tmp_path, [RuntimeError("x"), RuntimeError("y"),
                                      _order(0, "resting"), RuntimeError("z"),
                                      RuntimeError("w")])
    assert [o[1] for o in out] == [("o1", 1), ("o1", 2), ("o1", 0), ("o1", 1), ("o1", 2)]
    assert sent is False  # still tracked: never 3 in a row


# ---- a definitive 404 on get_order: look in the archived (historical) orders -------------

def _not_found():
    return KalshiAPIError("HTTP 404: not_found", status_code=404)


def _historical(orders, cursor=""):
    return {"orders": orders, "cursor": cursor}


def _reconcile_404(tmp_path, historical, *executions):
    """One reconcile where get_order is a 404 and get_historical_orders is `historical`."""
    async def go():
        db = await _db(tmp_path)
        client = AsyncMock()
        client.get_order = AsyncMock(side_effect=_not_found())
        client.get_historical_orders = historical
        client._make_authenticated_request = legacy_fills(*executions)
        (pos,) = await db.get_open_live_positions()
        result = await reconcile_resting_exit(pos, client, db)
        return result, await _row(db), await db.get_all_trade_logs(), client
    return asyncio.run(go())


def test_404_found_in_historical_books_fills_and_clears_the_id(tmp_path):
    other = _order(3, "executed", oid="zzz")["order"]
    mine = _order(10, "executed")["order"]
    hist = AsyncMock(side_effect=[_historical([other], "c2"), _historical([mine])] * 2)
    result, row, logs, client = _reconcile_404(tmp_path, hist, 10)
    assert result == "closed" and row == ("closed", 10, None, None)
    assert len(logs) == 1 and logs[0].quantity == 10 and logs[0].pnl == pytest.approx(2.0)
    assert hist.await_args_list[0].args == ("RX-1",) or hist.await_args_list[0].kwargs
    assert hist.await_count == 4


def test_404_found_canceled_with_partial_fill_shrinks_and_clears(tmp_path):
    hist = AsyncMock(return_value=_historical([_order(4, "canceled")["order"]]))
    result, row, logs, _ = _reconcile_404(tmp_path, hist, 4)
    assert result == "shrunk" and row == ("open", 6, None, None)
    assert len(logs) == 1 and logs[0].quantity == 4


def test_404_not_found_in_historical_keeps_the_id_and_counts_a_failure(tmp_path, capsys, caplog):
    hist = AsyncMock(return_value=_historical([_order(10, "executed", oid="other")["order"]]))
    result, row, logs, _ = _reconcile_404(tmp_path, hist)
    assert result == "unchanged" and row == ("open", 10, "o1", 0.0) and logs == []


def test_404_historical_paging_is_capped(tmp_path):
    hist = AsyncMock(side_effect=[_historical([], str(i)) for i in range(6)])
    result, row, logs, _ = _reconcile_404(tmp_path, hist)
    assert result == "unchanged" and row[2] == "o1"
    assert hist.await_count == 5


@pytest.mark.parametrize("last", [
    {"orders": [_order(1, "executed")["order"]]},
    {"orders": None}, {"orders": [], "cursor": "again"}, {},
])
def test_404_lookup_needs_all_archive_pages_to_agree(tmp_path, last):
    hist = AsyncMock(side_effect=[_historical([_order(2, "canceled")["order"]], "again"), last])
    result, row, logs, _ = _reconcile_404(tmp_path, hist)
    assert result == "unchanged" and row == ("open", 10, "o1", 0.0) and not logs
    assert hist.await_count == 2


def test_404_historical_lookup_error_keeps_the_id(tmp_path):
    hist = AsyncMock(side_effect=RuntimeError("HTTP 503"))
    result, row, logs, _ = _reconcile_404(tmp_path, hist)
    assert result == "unchanged" and row == ("open", 10, "o1", 0.0) and logs == []


@pytest.mark.parametrize("err", [KalshiAPIError("HTTP 503", status_code=503),
                                 KalshiAPIError("HTTP 400: bad", status_code=400),
                                 KalshiAPIError("no status"), RuntimeError("timeout"),
                                 KalshiAPIError("HTTP 404 text only")])
def test_anything_but_a_definitive_404_never_hits_historical(tmp_path, err):
    async def go():
        db = await _db(tmp_path)
        client = AsyncMock()
        client.get_order = AsyncMock(side_effect=err)
        (pos,) = await db.get_open_live_positions()
        result = await reconcile_resting_exit(pos, client, db)
        return result, await _row(db), client
    result, row, client = asyncio.run(go())
    assert result == "unchanged" and row == ("open", 10, "o1", 0.0)
    client.get_historical_orders.assert_not_awaited()


# ---- settlement must not book contracts an unreconciled exit may have sold ---------------

def test_resolution_is_not_booked_while_an_exit_order_is_unreconciled(tmp_path):
    from kalshi_toolbox.jobs.track import run_tracking
    client = AsyncMock()
    client.get_order = AsyncMock(side_effect=RuntimeError("HTTP 503"))
    client.get_market = AsyncMock(side_effect=lambda ticker: {"market": {
        "ticker": ticker, "status": "finalized", "result": "yes",
        "settlement_ts": datetime.now(timezone.utc).isoformat(),
    }})

    async def go():
        db = await _db(tmp_path)
        with patch("kalshi_toolbox.jobs.track.KalshiClient", return_value=client):
            await run_tracking(db_manager=db, live=True)
            blocked = (await _row(db), await db.get_all_trade_logs())
            # exit actually sold 6 of 10 meanwhile; the read now works
            client.get_order = AsyncMock(return_value=_order(6, "executed"))
            client._make_authenticated_request = legacy_fills(6)
            await run_tracking(db_manager=db, live=True)
        return blocked, await _row(db), await db.get_all_trade_logs()
    (b_row, b_logs), row, logs = asyncio.run(go())
    assert b_row == ("open", 10, "o1", 0.0) and b_logs == []
    assert row[0] == "closed" and row[2] is None
    assert sorted(trade.quantity for trade in logs) == [4, 6]  # the sale (6) + settlement of the rest
    sale = next(trade for trade in logs if trade.quantity == 6)
    assert sale.exit_price == pytest.approx(0.60)


# --- exit order ids: missing id, read-failure reset, sub-cent fills ----------

def _reconcile_fill(tmp_path, order):
    from kalshi_toolbox.jobs.execute import reconcile_exit_fill

    async def go():
        db = await _db(tmp_path, exit_order=None)
        (pos,) = await db.get_open_live_positions()
        result = await reconcile_exit_fill(pos, {"order": order}, True, 0.60, db, "test")
        return result, await _row(db), await db.get_all_trade_logs()
    return asyncio.run(go())


@pytest.mark.parametrize("order", [
    {"status": "resting", "fill_count_fp": "0.00"},
    {"status": "resting", "fill_count_fp": "4.00"},
    {"order_id": "o7", "status": "resting", "fill_count_fp": "0.004"},
    {"order_id": "o7", "client_order_id": "never-sent", "fill_count": "4.00"},
])
def test_unclaimed_exit_cannot_create_a_sale_or_install_an_arbitrary_order(tmp_path, order):
    result, row, logs = _reconcile_fill(tmp_path, order)
    assert result == "none"
    assert row == ("open", 10, None, None) and logs == []


def test_unexplained_prior_read_failures_block_a_new_sell(tmp_path):
    async def go():
        db = await _db(tmp_path, exit_order=None)
        async with aiosqlite.connect(db.db_path) as conn:
            await conn.execute("UPDATE positions SET exit_order_read_failures = 2")
            await conn.commit()
        await place_profit_taking_orders(db, FakeKalshi(fill=4, yes_cents=60), live=True)
        async with aiosqlite.connect(db.db_path) as conn:
            cur = await conn.execute("SELECT exit_order_id, exit_order_read_failures "
                                     "FROM positions WHERE market_id = 'RX-1'")
            return await cur.fetchone()
    assert asyncio.run(go()) == (None, 2)


def test_a_partial_ioc_exit_under_a_halt_stores_no_resting_id(tmp_path):
    # Immediate-or-cancel: the unfilled rest is gone, so there is nothing to track.
    # A stored id here would block every later exit for this position.
    async def go():
        db = await _db(tmp_path, exit_order=None)
        await place_profit_taking_orders(db, FakeKalshi(fill=4, yes_cents=60, ioc=True),
                                         live=True)
        return await _row(db), await db.get_all_trade_logs()
    row, logs = asyncio.run(go())
    assert row == ("open", 6, None, None)
    assert [trade.quantity for trade in logs] == [4]


def test_one_crashing_reconcile_does_not_stop_the_others_or_the_exit_pass(tmp_path):
    from kalshi_toolbox.jobs.track import run_tracking
    seen = []

    async def reconcile(position, client, db):
        seen.append(position.market_id)
        if position.market_id == "RX-1":
            raise RuntimeError("reconcile crashed")

    client = AsyncMock()
    client.get_market = AsyncMock(return_value={"market": {"status": "active"}})
    profit = AsyncMock(return_value={"orders_placed": 0})
    stop = AsyncMock(return_value={"orders_placed": 0})

    async def go():
        db = await _db(tmp_path)
        other = Position(market_id="RX-2", side="YES", entry_price=0.40, quantity=5,
                         timestamp=datetime.now(), rationale="r", live=True, status="open")
        other.id = await db.add_position(other)
        await db.set_exit_order(other.id, "o2", 0.0)
        with patch("kalshi_toolbox.jobs.track.KalshiClient", return_value=client), \
             patch("kalshi_toolbox.jobs.execute.reconcile_resting_exit", reconcile), \
             patch("kalshi_toolbox.jobs.execute.place_profit_taking_orders", profit), \
             patch("kalshi_toolbox.jobs.execute.place_stop_loss_orders", stop):
            await run_tracking(db_manager=db, live=True)
    asyncio.run(go())
    assert sorted(seen) == ["RX-1", "RX-2"]
    profit.assert_awaited_once()
    stop.assert_awaited_once()


def test_an_ioc_exit_that_filled_nothing_books_nothing(tmp_path):
    from kalshi_toolbox.jobs.execute import reconcile_exit_fill

    async def go():
        db = await _db(tmp_path, exit_order=None)
        (pos,) = await db.get_open_live_positions()
        response = {"order": {"status": "canceled", "fill_count_fp": "0.00"}, "reduce_only_ioc": True}
        result = await reconcile_exit_fill(pos, response, False, 0.60, db, "test")
        return result, await _row(db), await db.get_all_trade_logs()

    result, row, logs = asyncio.run(go())
    assert result == "none"
    assert row == ("open", 10, None, None) and logs == []
