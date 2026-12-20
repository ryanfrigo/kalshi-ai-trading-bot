"""One interrupted order can consume the shared budget for another market."""

import asyncio
import sqlite3
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from kalshi_toolbox.agent.receipt_check import check_database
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


@pytest.mark.parametrize(
    "bad",
    [
        EntryReceipt("rejected", "order"),
        EntryReceipt("rejected", fill_count="0"),
        EntryReceipt("unfilled", "order", "0.01"),
        EntryReceipt("unfilled", None, "0"),
        EntryReceipt("unfilled", "order", "0", "0.51"),
        EntryReceipt("unfilled", "order", "0", average_fee="0"),
        EntryReceipt("review", "order", "1", "0.51"),
        EntryReceipt("filled", "order", "4.01", "0.51"),
        EntryReceipt("filled", "order", "3.99", "0.51"),
        EntryReceipt("partial", "order", "4", "0.51"),
        EntryReceipt("partial", "order", "0", "0.51"),
        EntryReceipt("partial", "order", "1.001", "0.51"),
        EntryReceipt("partial", "order", "1", "0"),
        EntryReceipt("partial", "order", "1", "0.520001"),
        EntryReceipt("partial", "order", "1", "0.51", "-0.01"),
        EntryReceipt("partial", "order", "1", "0.51", "0.0000001"),
        EntryReceipt("partial", None, "1", "0.51"),
        EntryReceipt("partial", "coid:local", "1", "0.51"),
        EntryReceipt("partial", "not/a/detail-id", "1", "0.51"),
    ],
)
async def test_inconsistent_entry_cannot_release_the_claim_or_create_inventory(ledger, bad):
    first = await add(ledger, "FIRST", live=False)
    assert await claim(ledger, first)
    with pytest.raises(ValueError):
        await ledger.finish_entry(first.id, "buy-FIRST", bad, expected=first, limit_cents=52)

    reopened = DatabaseManager(ledger.db_path)
    await reopened.initialize()
    assert rows(reopened, "SELECT live,quantity,entry_price FROM positions") == [(0, 4, 0.55)]
    assert rows(
        reopened, "SELECT state,order_id,fill_count,average_price,average_fee FROM entry_receipts"
    ) == [("pending", None, None, None, None)]
    assert not await claim(reopened, await add(reopened, "SECOND", live=False))


@pytest.mark.parametrize("sale", [False, True])
async def test_detail_lookup_must_accept_a_saved_order_id(ledger, sale):
    first = await add(ledger, "FIRST", live=sale)
    assert await claim(ledger, first)
    if sale:
        request = intent(first)
        receipt = ExitReceipt(
            "terminal", "order-1", Decimal("1.25"), Decimal(0), Decimal("0.65"), Decimal(0), True
        )
        with pytest.raises(ValueError):
            await ledger.finish_exit(
                request.pending(first), request, replace(receipt, order_id="not/a/detail-id")
            )
        assert rows(ledger, "SELECT state,order_id FROM exit_receipts") == [("pending", None)]
        assert rows(ledger, "SELECT quantity,exit_order_id FROM positions") == [
            (4, "coid:sell-FIRST")
        ]
        assert await ledger.finish_exit(request.pending(first), request, receipt)
        table = "exit_receipts"
    else:
        receipt = EntryReceipt("partial", "order-1", "1.25", "0.52", "0")
        assert await ledger.finish_entry(
            first.id, "buy-FIRST", receipt, expected=first, limit_cents=52
        )
        table = "entry_receipts"

    path = Path(ledger.db_path)
    assert check_database(path) == []
    with sqlite3.connect(path) as conn:
        conn.execute(f"UPDATE {table} SET order_id='not/a/detail-id'")
    before = path.read_bytes()
    assert check_database(path) == ["exits" if sale else "entries"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("damage", ["missing terms", "empty count", "invalid limit", "id alias"])
async def test_rejection_needs_an_intact_pending_claim(ledger, damage):
    first = await add(ledger, "FIRST", live=False)
    assert await claim(ledger, first)
    with sqlite3.connect(ledger.db_path) as conn:
        if damage == "missing terms":
            conn.execute("ALTER TABLE entry_receipts RENAME TO recovered")
            conn.execute("CREATE TABLE entry_receipts AS SELECT * FROM recovered")
            conn.execute("UPDATE entry_receipts SET requested_count=NULL, limit_cents=NULL")
        elif damage == "empty count":
            conn.execute("UPDATE entry_receipts SET requested_count=0")
        elif damage == "invalid limit":
            conn.execute("UPDATE entry_receipts SET limit_cents=100")
    key = True if damage == "id alias" else first.id
    with pytest.raises(ValueError):
        await ledger.finish_entry(key, "buy-FIRST", EntryReceipt("rejected"))
    assert rows(ledger, "SELECT state FROM entry_receipts") == [("pending",)]


async def test_a_position_cannot_round_a_large_fractional_fill(ledger):
    proposal = replace(candidate(), quantity=10**16)
    proposal.id = await ledger.add_position(proposal)
    assert await claim(ledger, proposal)
    bad = EntryReceipt("partial", "order", "9999999999999999.99", "0.51", "0")
    with pytest.raises(ValueError):
        await ledger.finish_entry(proposal.id, "buy-DEMO-A", bad, expected=proposal, limit_cents=52)
    assert rows(ledger, "SELECT state FROM entry_receipts") == [("pending",)]
    assert rows(ledger, "SELECT live,quantity FROM positions") == [(0, 10**16)]


@pytest.mark.parametrize("alias", [True, 1, 1.0])
async def test_numeric_alias_cannot_acknowledge_a_text_request(ledger, alias):
    proposal = await add(ledger, "FIRST", live=False)
    text = str(int(alias)) if type(alias) is bool else str(alias)
    assert await ledger.begin_entry(proposal, text, 52)
    with pytest.raises(ValueError):
        await ledger.finish_entry(proposal.id, alias, EntryReceipt("rejected"))
    assert rows(ledger, "SELECT state FROM entry_receipts") == [("pending",)]
    assert await ledger.finish_entry(proposal.id, text, EntryReceipt("rejected"))


async def test_confirmed_fill_without_fee_changes_inventory_and_requires_review(ledger):
    proposal = await add(ledger, "FIRST", live=False)
    assert await claim(ledger, proposal)
    assert await ledger.finish_entry(
        proposal.id,
        "buy-FIRST",
        EntryReceipt("partial", "order", "0.01", "0.519999"),
        expected=proposal,
        limit_cents=52,
    )
    assert rows(ledger, "SELECT live,quantity,entry_price FROM positions") == [(1, 0.01, 0.519999)]
    assert rows(ledger, "SELECT average_fee FROM entry_receipts") == [(None,)]
    assert check_database(Path(ledger.db_path)) == ["entries"]


@pytest.mark.parametrize(
    "edit",
    [
        {"filled": Decimal("1.250")},
        {"remaining": Decimal("-0")},
        {"remaining": Decimal("0.000")},
        {"proceeds": Decimal("0.650000001")},
        {"fees": Decimal("0.000000001")},
        {"fees": Decimal("1000000000000000000")},
        {"fees": Decimal("1E-1000000")},
        {"fees": Decimal("1E+1000000")},
        {"fees": Decimal("-0.00")},
        {"fees": Decimal("Infinity")},
        {"fees": Decimal("NaN")},
        {"fees": 0.01},
        {"filled": Decimal(0), "proceeds": Decimal(0), "fees": Decimal(0)},
        {"filled": Decimal(0), "proceeds": Decimal(0), "fees": Decimal("0.01")},
    ],
)
async def test_unreadable_sale_cannot_release_the_hold_or_shrink_inventory(ledger, edit):
    first = await add(ledger, "FIRST", live=True)
    assert await claim(ledger, first)
    request = intent(first)
    pending = request.pending(first)
    good = ExitReceipt(
        "terminal", "sale", Decimal("1.25"), Decimal(0), Decimal("0.65"), Decimal("0.01"), True
    )
    with pytest.raises(ValueError):
        await ledger.finish_exit(pending, request, replace(good, **edit))

    reopened = DatabaseManager(ledger.db_path)
    await reopened.initialize()
    assert rows(reopened, "SELECT quantity,exit_order_id FROM positions") == [
        (4, "coid:sell-FIRST")
    ]
    assert rows(reopened, "SELECT state,order_id,fees FROM exit_receipts") == [
        ("pending", None, None)
    ]
    assert not await reopened.get_all_trade_logs()
    assert not await claim(reopened, await add(reopened, "SECOND", live=False))
    assert await reopened.finish_exit(pending, request, good)
    assert len(await reopened.get_all_trade_logs()) == 1
    assert check_database(Path(reopened.db_path)) == []


@pytest.mark.parametrize("fee", [None, Decimal("0.00000001"), Decimal("0.00000000")])
async def test_sale_accepts_eight_decimal_totals_and_preserves_an_unknown_fee(ledger, fee):
    first = await add(ledger, "FIRST", live=True)
    assert await claim(ledger, first)
    request = intent(first)
    receipt = ExitReceipt(
        "terminal", "sale", Decimal("0.01"), Decimal("0.00"), Decimal("0.00520001"), fee, True
    )
    assert await ledger.finish_exit(request.pending(first), request, receipt)
    reopened = DatabaseManager(ledger.db_path)
    await reopened.initialize()
    assert rows(reopened, "SELECT quantity,exit_order_id FROM positions") == [(3.99, None)]
    assert rows(reopened, "SELECT proceeds,fees FROM exit_receipts") == [
        ("0.00520001", format(fee, "f") if fee is not None else None)
    ]
    assert check_database(Path(reopened.db_path)) == (["exits"] if fee is None else [])
