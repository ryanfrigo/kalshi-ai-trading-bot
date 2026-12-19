"""Durable SQLite exit claims. Fictional rows and an in-process fake only."""

import asyncio
import sqlite3
from dataclasses import replace
from datetime import datetime
from decimal import Context, Decimal, Inexact, ROUND_DOWN, ROUND_UP, localcontext
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError, KalshiOrderBlocked
from kalshi_toolbox.jobs.execute import place_sell_limit_order, reconcile_exit_fill
from kalshi_toolbox.utils.database import DatabaseManager, Position


def accepted(kw, **changes):
    price = "0.62" if kw["side"] == "yes" else "0.38"
    order = dict(
        order_id="fiction-order",
        client_order_id=kw["client_order_id"],
        fill_count=f"{kw['count']:.2f}",
        remaining_count="0.00",
        average_fill_price=price,
        average_fee_paid="0.0123",
    )
    return {
        "order": dict(order, **changes),
        **({"reduce_only_ioc": True} if kw.get("reduce_only") is True else {}),
    }


class Desk:
    def __init__(self):
        self._held_on_side = AsyncMock(return_value=Decimal("10.00"))
        self.get_orders = AsyncMock(return_value={"orders": [], "cursor": ""})
        self.sent = []
        self.send = lambda kw: accepted(kw)

    async def place_order(self, **kw):
        self.sent.append(kw)
        return self.send(kw)


async def open_case(path, side="YES"):
    db = DatabaseManager(str(path))
    await db.initialize()
    pos = Position("FICTION", side, 0.4, 10, datetime(2026, 1, 1), live=True)
    pos.id = await db.add_position(pos)
    return db, pos, Desk()


@pytest.fixture
async def case(tmp_path):
    return await open_case(tmp_path / "local.db")


def read(db, sql="SELECT * FROM exit_receipts"):
    with sqlite3.connect(db.db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql)]


def run(case, output=None, live=True, price=0.60):
    db, pos, ex = case
    return place_sell_limit_order(pos, price, db, ex, order_out=output, live=live)


async def test_persisted_before_dispatch_and_crash_cannot_resubmit(case):
    db, pos, ex = case
    observed = []

    def interrupt(kw):
        observed.extend(read(db))
        raise asyncio.CancelledError

    ex.send = interrupt
    with pytest.raises(asyncio.CancelledError):
        await run(case)
    coid = ex.sent[0]["client_order_id"]
    [saved] = observed
    assert saved["state"] == "pending" and saved["client_order_id"] == coid
    assert ex.sent[0]["reduce_only"] is True and "expiration_ts" not in ex.sent[0]
    assert saved["ioc"] == 1
    assert saved["limit_cents"] == 60 and Decimal(saved["requested_count"]) == 10
    again = DatabaseManager(db.db_path)
    await again.initialize()
    [held] = await again.get_open_live_positions()
    assert held.exit_order_id == "coid:" + coid and held.exit_request_id == coid
    assert not await run((again, held, ex))
    assert not await run((db, pos, ex))
    assert len(ex.sent) == 1 and not await again.get_all_trade_logs()


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("fixture"),
        RuntimeError("fixture"),
        KalshiAPIError("fixture", status_code=409),
        KalshiAPIError("fixture", status_code=408),
        KalshiAPIError("fixture", status_code=503),
    ],
)
async def test_unverified_errors_leave_durable_request(case, error):
    db, pos, ex = case

    def fail(kw):
        raise error

    ex.send = fail
    assert not await run(case)
    [saved] = read(db)
    assert saved["state"] == "pending" and saved["order_id"] is None
    assert not await run(case)
    assert len(ex.sent) == 1


@pytest.mark.parametrize(
    "error", [KalshiOrderBlocked("local"), KalshiAPIError("bad", status_code=400)]
)
async def test_refusal_clears_hold_but_a_stale_worker_cannot_dispatch(case, error):
    db, pos, ex = case
    stale = replace(pos)

    def fail(kw):
        raise error

    ex.send = fail
    assert not await run(case)
    [saved] = read(db)
    [row] = await db.get_open_live_positions()
    assert saved["state"] == "rejected" and row.exit_order_id is None
    assert saved["ioc"] == 1
    assert not await run((db, stale, ex)) and len(ex.sent) == 1
    ex.send = lambda kw: accepted(kw)
    assert await run((db, row, ex)) and len(read(db)) == 2


async def test_two_connections_dispatch_only_once_and_store_one_close(case):
    db, pos, ex = case
    other = DatabaseManager(db.db_path)
    result = await asyncio.gather(run(case), run((other, replace(pos), ex)))
    assert sorted(result) == [False, True] and len(ex.sent) == 1
    assert not await db.get_open_live_positions()
    [sale] = await db.get_all_trade_logs()
    assert sale.exit_price == 0.62 and sale.pnl == pytest.approx(2.2)
    [saved] = read(db)
    assert saved["state"] == "terminal" and saved["order_id"] == "fiction-order"
    assert saved["ioc"] == 1
    assert Decimal(saved["proceeds"]) == Decimal("6.2")
    assert Decimal(saved["fees"]) == Decimal("0.123")


@pytest.mark.parametrize("side", ["YES", "NO"])
async def test_partial_is_atomic_uses_received_price_and_cannot_be_logged_twice(tmp_path, side):
    db, pos, ex = case = await open_case(tmp_path / "sample.db", side)

    def partial(kw):
        return accepted(kw, fill_count="2.25", remaining_count="0.00")

    ex.send = partial
    out = {}
    ok = await run(case, out)
    [held] = await db.get_open_live_positions()
    [saved] = read(db)
    assert saved["state"] == "terminal" and saved["ioc"] == 1 and not ok
    assert Decimal(saved["proceeds"]) == Decimal("1.395")
    assert Decimal(saved["fees"]) == Decimal("0.027675")
    assert held.quantity == 7.75
    assert held.exit_order_id is None
    await reconcile_exit_fill(pos, out, ok, 0.60, db, "test")
    await reconcile_exit_fill(pos, out, ok, 0.60, db, "test")
    [sale] = await db.get_all_trade_logs()
    assert sale.quantity == 2.25 and sale.exit_price == 0.62 and sale.strategy is None
    assert "under risk halt" not in sale.rationale


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"reduce_only_ioc": False},
        {"reduce_only_ioc": 1},
        {"reduce_only_ioc": True, "time_in_force": "good_till_canceled"},
        {"reduce_only_ioc": True, "reduce_only": False},
        {"reduce_only_ioc": True, "status": "resting", "remaining_count": "7.75"},
        {"reduce_only_ioc": True, "remaining_count": "7.75"},
    ],
)
async def test_unknown_exit_terms_cannot_book_or_retry_even_with_a_reported_fill(case, change):
    db, pos, ex = case

    def incompatible(kw):
        order = accepted(kw, fill_count="2.25")["order"]
        return {"order": order, **change}

    ex.send = incompatible
    output = {}
    assert not await run(case, output)
    [held] = await db.get_open_live_positions()
    [saved] = read(db)
    assert not output and saved["state"] == "pending" and saved["ioc"] == 1
    assert held.quantity == pos.quantity and held.exit_order_id.startswith("coid:")
    assert not await run((db, held, ex))
    assert len(ex.sent) == 1 and not await db.get_all_trade_logs()


@pytest.mark.parametrize("value", [0, None])
async def test_changed_ioc_marker_vetoes_commit_under_writer_lock(case, value):
    db, pos, ex = case

    def changed(kw):
        with sqlite3.connect(db.db_path) as conn:
            conn.execute("UPDATE exit_receipts SET ioc = ?", (value,))
        return accepted(kw)

    ex.send = changed
    assert not await run(case)
    [held] = await db.get_open_live_positions()
    assert held.quantity == pos.quantity and held.exit_order_id.startswith("coid:")
    assert not await db.get_all_trade_logs() and read(db)[0]["state"] == "pending"


@pytest.mark.parametrize(
    "change",
    [
        {"fill_count": "10.01"},
        {"fill_count": "0.001"},
        {"fill_count_fp": "2.00"},
        {"remaining_count": "1.00"},
        {"ticker": "OTHER"},
        {"client_order_id": "other"},
        {"client_order_id": None},
        {"order_id": "coid:other"},
        {"side": "bid"},
        {"average_fill_price": "0.599999"},
        {"average_fill_price": None},
        {"average_fee_paid": "-0.50"},
        {"subaccount_number": 2},
        {"recovered_by_client_order_id": True},
    ],
)
async def test_inconsistent_receipt_does_not_reach_the_log(case, change):
    db, pos, ex = case
    ex.send = lambda kw: accepted(kw, **change)
    out = {}
    assert not await run(case, out)
    [saved] = read(db)
    [held] = await db.get_open_live_positions()
    assert held.quantity == 10 and saved["state"] == "pending" and out == {}
    assert not await db.get_all_trade_logs()


@pytest.mark.parametrize("value", [1, "false", "true", None, object()])
async def test_only_boolean_true_may_even_start_exit_checks(case, value):
    db, pos, ex = case
    assert not await run(case, live=value)
    ex._held_on_side.assert_not_awaited()
    assert not ex.sent and not read(db)


@pytest.mark.parametrize("price", [True, 0.587, 0.005, 1, 0.9999, "0.60", float("nan")])
async def test_no_rounding_away_the_submitted_price(case, price):
    db, pos, ex = case
    assert not await run(case, price=price)
    assert not ex.sent and not read(db)


@pytest.mark.parametrize("rounding", [ROUND_UP, ROUND_DOWN])
@pytest.mark.parametrize("trap", [True, False])
async def test_exit_floor_and_fractional_size_ignore_decimal_context(case, rounding, trap):
    db, pos, ex = case
    ex._held_on_side.return_value = Decimal("3.29")
    with localcontext(Context(prec=1, rounding=rounding)) as ctx:
        ctx.traps[Inexact] = trap
        await run(case, price=Decimal("0.5800"))
        assert len(ex.sent) == 1
        assert (ex.sent[0]["yes_price"], ex.sent[0]["count"]) == (58, 3.29)
        [saved] = read(db)
        assert saved["limit_cents"] == 58 and saved["requested_count"] == "3.29"
        assert saved["state"] == "terminal" and saved["proceeds"] == "2.0398"
        assert not ctx.flags[Inexact]


@pytest.mark.parametrize("price", [0.58001, Decimal("0.58001"), Decimal("0.57999999999")])
async def test_low_precision_must_not_turn_a_subcent_sale_into_an_order(case, price):
    db, _, ex = case
    with localcontext(Context(prec=3)) as ctx:
        assert not await run(case, price=price)
        assert not ex.sent and not read(db) and not ctx.flags[Inexact]
    ex._held_on_side.assert_not_awaited()


@pytest.mark.parametrize("stage", ["claim", "log", "quantity", "receipt"])
async def test_injected_failure_never_commits_half_a_sale(case, stage):
    db, pos, ex = case
    event = {
        "claim": "INSERT ON exit_receipts",
        "log": "INSERT ON trade_logs",
        "quantity": "UPDATE OF quantity ON positions",
        "receipt": "UPDATE ON exit_receipts",
    }[stage]
    with sqlite3.connect(db.db_path) as conn:
        conn.execute(f"CREATE TRIGGER fail BEFORE {event} BEGIN SELECT RAISE(ABORT,'fixture'); END")
    assert not await run(case)
    [held] = await db.get_open_live_positions()
    assert held.quantity == 10 and not await db.get_all_trade_logs()
    if stage == "claim":
        assert not read(db) and not ex.sent and held.exit_order_id is None
    else:
        [saved] = read(db)
        assert (
            len(ex.sent) == 1
            and held.exit_order_id.startswith("coid:")
            and saved["state"] == "pending"
        )


async def test_the_exchange_cap_is_remembered_even_when_db_quantity_is_higher(case):
    db, pos, ex = case
    ex._held_on_side.return_value = Decimal("4.10")
    ex.send = lambda kw: accepted(kw, fill_count="4.11")
    assert not await run(case)
    [saved] = read(db)
    assert Decimal(saved["requested_count"]) == Decimal("4.10")
    assert saved["state"] == "pending" and not await db.get_all_trade_logs()


async def test_old_database_keeps_its_prior_positions_and_active_ids(tmp_path):
    path = tmp_path / "old.db"
    db, pos, ex = await open_case(path)
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE positions SET exit_order_id='old',exit_order_filled=2")
        conn.execute("DROP TABLE exit_receipts")
        conn.execute("ALTER TABLE positions DROP COLUMN exit_request_id")
    await asyncio.gather(db.initialize(), DatabaseManager(str(path)).initialize())
    [old] = await db.get_open_live_positions()
    assert old.id == pos.id and old.quantity == 10 and old.exit_request_id is None
    assert old.exit_order_id == "old" and old.exit_order_filled == 2
    assert not read(db)


async def test_unknown_order_blocks_legacy_clear_void_replace_and_settlement(case):
    from kalshi_toolbox.utils.database import TradeLog

    db, pos, ex = case
    ex.send = lambda kw: None
    assert not await run(case)
    [held] = await db.get_open_live_positions()
    assert not await db.set_exit_order(held.id, None, None)
    assert not await db.set_exit_order(held.id, None, None, expected=held)
    await db.update_position_status(held.id, "voided")
    assert await db.add_position(replace(pos, id=None)) is None
    sale = TradeLog(pos.market_id, "YES", 0.4, 1.0, 10, 6.0, pos.timestamp, datetime.now(), "test")
    for expected in (None, pos, held):
        assert not await db.record_partial_exit(
            held.id, sale, 10, expected=expected, status="closed"
        )
    assert await db.get_open_live_positions() == [held] and not await db.get_all_trade_logs()


async def test_an_order_id_cannot_be_reused_for_another_position(case):
    db, pos, ex = case
    assert await run(case)
    other = replace(pos, id=None, market_id="SECOND")
    other.id = await db.add_position(other)
    assert not await run((db, other, ex))
    [sale] = await db.get_all_trade_logs()
    assert sale.market_id == "FICTION"
    [held] = await db.get_open_live_positions()
    assert held.id == other.id and held.exit_order_id.startswith("coid:")
    assert {r["state"] for r in read(db)} == {"pending", "terminal"}


async def test_changed_position_during_request_cannot_credit_a_sale(case):
    db, pos, ex = case

    def change(kw):
        with sqlite3.connect(db.db_path) as conn:
            conn.execute("UPDATE positions SET entry_price = 0.20")
        return accepted(kw)

    ex.send = change
    assert not await run(case)
    [held] = await db.get_open_live_positions()
    assert (
        held.entry_price == 0.20 and held.quantity == 10 and held.exit_order_id.startswith("coid:")
    )
    assert not await db.get_all_trade_logs()


async def test_missing_fee_is_unknown_and_an_unfilled_terminal_exit_releases_only_the_hold(case):
    db, pos, ex = case

    def empty(kw):
        return {
            "reduce_only_ioc": True,
            "order": {
                "order_id": "none",
                "client_order_id": kw["client_order_id"],
                "fill_count": "0.00",
                "remaining_count": "0.00",
                "status": "canceled",
            },
        }

    ex.send = empty
    assert not await run(case)
    [held] = await db.get_open_live_positions()
    assert held.exit_order_id is None and held.quantity == 10
    assert not await db.get_all_trade_logs()

    def without_fee(kw):
        row = accepted(kw)
        del row["order"]["average_fee_paid"]
        return row

    ex.send = without_fee
    assert await run((db, held, ex))
    assert all(r["fees"] is None for r in read(db))


@pytest.mark.parametrize(
    "change",
    [
        "stop_loss_price = 0.15",
        "take_profit_price = 0.75",
        "max_hold_hours = 2",
        "target_confidence_change = 0.25",
        "confidence = 0.76",
    ],
)
async def test_edits_to_targets_invalidate_a_pending_decision_before_the_claim(case, change):
    db, pos, ex = case
    with sqlite3.connect(db.db_path) as conn:
        conn.execute(f"UPDATE positions SET {change} WHERE id=?", (pos.id,))
    assert not await run(case)
    assert ex.sent == [] and read(db) == []
