"""One interrupted order can consume the shared budget for another market."""
import asyncio
import sqlite3
from dataclasses import replace
from decimal import Decimal

import pytest

from kalshi_toolbox.utils.database import DatabaseManager
from kalshi_toolbox.utils.entry_receipts import EntryReceipt
from kalshi_toolbox.utils.exit_receipts import ExitIntent, ExitReceipt
from tests.test_entry_isolation import candidate, rows


@pytest.fixture
async def ledger(tmp_path):
    db = DatabaseManager(str(tmp_path / "shared.db"))
    await db.initialize()
    return db


async def add(db, ticker, *, live):
    pos = replace(candidate(live=live), market_id=ticker)
    pos.id = await db.add_position(pos)
    assert pos.id
    return pos


def intent(pos):
    return ExitIntent("sell-" + pos.market_id, Decimal("2"), 52)


async def claim(db, pos):
    if pos.live:
        return await db.begin_exit(pos, intent(pos))
    return await db.begin_entry(pos, "buy-" + pos.market_id, 52)


@pytest.mark.parametrize("sides", [(False, False), (True, True), (True, False)])
async def test_only_one_unconfirmed_submission_can_share_a_budget(ledger, sides):
    first, second = [await add(ledger, f"TEST-{i}", live=live) for i, live in enumerate(sides)]
    results = await asyncio.gather(
        claim(ledger, first), claim(DatabaseManager(ledger.db_path), second)
    )
    assert sorted(results) == [False, True]
    assert (
        rows(
            ledger,
            """SELECT
            (SELECT COUNT(*) FROM entry_receipts) + (SELECT COUNT(*) FROM exit_receipts)""",
        )
        == [(1,)]
    )


@pytest.mark.parametrize(
    "state", ["pending-buy", "review", "pending-sale", "old-request", "old-order"]
)
async def test_a_different_market_is_still_held_after_reopening(ledger, state):
    buy = await add(ledger, "FIRST", live=False)
    sale = await add(ledger, "SECOND", live=True)
    if state in {"pending-buy", "review"}:
        assert await claim(ledger, buy)
        if state == "review":
            await ledger.finish_entry(buy.id, "buy-FIRST", EntryReceipt("review"))
    elif state == "pending-sale":
        assert await claim(ledger, sale)
    else:
        marker = "coid:earlier" if state == "old-request" else "exchange-id"
        with sqlite3.connect(ledger.db_path) as conn:
            conn.execute("UPDATE positions SET exit_order_id=? WHERE id=?", (marker, sale.id))

    reopened = DatabaseManager(ledger.db_path)
    await reopened.initialize()
    # Imports, reads and reconciliation must remain possible during the hold.
    entry = await add(reopened, "THIRD", live=False)
    exit_pos = await add(reopened, "FOURTH", live=True)
    assert await reopened.get_open_live_positions()
    assert not await claim(reopened, entry)
    assert not await claim(reopened, exit_pos)
    assert await reopened.add_position(candidate(), reserve_market=True) is None


@pytest.mark.parametrize("sale", [True, False])
async def test_a_verified_refusal_releases_the_shared_budget(ledger, sale):
    first = await add(ledger, "FIRST", live=sale)
    next_order = await add(ledger, "SECOND", live=not sale)
    assert await claim(ledger, first)
    assert not await claim(ledger, next_order)
    if sale:
        request = intent(first)
        assert await ledger.finish_exit(request.pending(first), request, ExitReceipt.rejected())
    else:
        await ledger.finish_entry(first.id, "buy-FIRST", EntryReceipt("rejected"))
    assert await claim(ledger, next_order)


@pytest.mark.parametrize("state", ["resting", "pending"])
async def test_exit_receipt_survives_loss_of_the_position_row(ledger, state):
    first = await add(ledger, "FIRST", live=True)
    assert await claim(ledger, first)
    with sqlite3.connect(ledger.db_path) as conn:
        conn.execute("DELETE FROM positions WHERE id=?", (first.id,))
        if state == "resting":
            conn.execute("UPDATE exit_receipts SET state='resting', order_id='fiction', ioc=0")
    assert await ledger.add_position(candidate(), reserve_market=True) is None
    assert not await claim(ledger, await add(ledger, "OTHER", live=True))


@pytest.mark.parametrize(
    "edit",
    [
        "exit_request_id='lost'",
        "exit_order_filled=1",
        "exit_order_read_failures=1",
    ],
)
async def test_broken_exit_references_leave_a_hold(ledger, edit):
    first = await add(ledger, "FIRST", live=True)
    with sqlite3.connect(ledger.db_path) as conn:
        conn.execute(f"UPDATE positions SET {edit} WHERE id=?", (first.id,))
    assert await ledger.add_position(candidate(), reserve_market=True) is None


async def test_confirmed_entry_releases_other_markets_without_erasing_evidence(ledger):
    first = await add(ledger, "FIRST", live=False)
    assert await claim(ledger, first)
    await ledger.finish_entry(
        first.id,
        "buy-FIRST",
        EntryReceipt("partial", "fiction", "2.00", "0.51", "0.01"),
        expected=first,
        limit_cents=52,
    )
    assert await ledger.add_position(candidate(), reserve_market=True)
    assert rows(ledger, "SELECT state,fill_count FROM entry_receipts") == [("partial", "2.00")]


async def test_changed_cost_basis_on_a_released_exit_is_still_inconsistent(ledger):
    first = await add(ledger, "FIRST", live=True)
    request = intent(first)
    assert await claim(ledger, first)
    assert await ledger.finish_exit(request.pending(first), request, ExitReceipt.rejected())
    with sqlite3.connect(ledger.db_path) as conn:
        conn.execute("UPDATE positions SET entry_price=0.47 WHERE id=?", (first.id,))
    assert await ledger.add_position(candidate(), reserve_market=True) is None
