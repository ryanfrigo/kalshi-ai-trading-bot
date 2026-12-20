"""A matching total cannot make an invalid partial sale safe to credit."""

import sqlite3
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, Inexact, localcontext
from pathlib import Path

import pytest

from kalshi_toolbox.agent.receipt_check import check_database
from kalshi_toolbox.utils.database import DatabaseManager
from kalshi_toolbox.utils.exit_fills import SaleFill, check_fills
from kalshi_toolbox.utils.exit_receipts import ExitIntent, ExitReceipt
from tests.test_entry_isolation import candidate, rows


@pytest.fixture
async def sale(tmp_path):
    ledger = DatabaseManager(str(tmp_path / "invented.db"))
    await ledger.initialize()
    position = candidate(live=True)
    position.id = await ledger.add_position(position)
    intent = ExitIntent("sell-first", Decimal(2), 52)
    assert await ledger.begin_exit(position, intent)
    saved = await ledger.get_exit_receipt(intent.client_id)
    start = datetime.strptime(saved["created_at"], "%Y-%m-%d %H:%M:%S")
    stamp = start.replace(tzinfo=timezone.utc).isoformat(timespec="microseconds")
    parts = tuple(
        SaleFill(key, "sale", key, stamp, Decimal(1), Decimal("0.77"), Decimal("0.005"), taker)
        for key, taker in (("a", True), ("b", False))
    )
    receipt = ExitReceipt(
        "terminal", "sale", Decimal(2), Decimal(0), Decimal("1.54"), Decimal("0.01"), True
    )
    return ledger, intent.pending(position), intent, receipt, parts


@pytest.mark.parametrize(
    "left,right",
    [
        (dict(quantity=Decimal(0)), dict(quantity=Decimal(2))),
        (dict(quantity=Decimal(-1)), dict(quantity=Decimal(3))),
        (dict(quantity=Decimal("1.001")), dict(quantity=Decimal("0.999"))),
        (
            dict(quantity=Decimal(".50"), price=Decimal(".50")),
            dict(quantity=Decimal("1.50"), price=Decimal(".86")),
        ),
        (dict(price=Decimal("1.00")), dict(price=Decimal("0.54"))),
        (dict(price=Decimal(".77001")), dict(price=Decimal(".76999"))),
        (dict(fee=Decimal("-0.01")), dict(fee=Decimal("0.02"))),
        (dict(fee=Decimal("-0.00")), dict(fee=Decimal("0.01"))),
        (dict(fee=Decimal("0.0050001")), dict(fee=Decimal("0.0049999"))),
        (dict(is_taker=1), {}),
        (dict(is_taker="1"), {}),
        (dict(fill_id=""), {}),
        (dict(trade_id=" "), {}),
        (dict(trade_id="other"), {}),
        (dict(created="1900-01-01T00:00:00+00:00"), {}),
        (dict(created="9999-01-01T00:00:00+00:00"), {}),
        (dict(created="not a date"), {}),
        (dict(fee=Decimal("NaN")), {}),
        (dict(price=Decimal("Infinity")), {}),
        (dict(quantity=Decimal("1E-1000000")), {}),
        (dict(fee=Decimal("1E+1000000")), {}),
        (dict(quantity=True), {}),
    ],
)
async def test_bad_fill_preserves_claim_logs_and_quantity(sale, left, right):
    ledger, held, intent, receipt, parts = sale
    bad = (replace(parts[0], **left), replace(parts[1], **right))
    with pytest.raises(ValueError):
        await ledger.finish_exit(held, intent, receipt, fills=bad)

    reopened = DatabaseManager(ledger.db_path)
    await reopened.initialize()
    assert rows(reopened, "SELECT * FROM exit_fills") == []
    assert rows(reopened, "SELECT state,filled,fill_evidence FROM exit_receipts") == [
        ("pending", "0", "aggregate")
    ]
    assert rows(reopened, "SELECT quantity,exit_order_id FROM positions") == [
        (4, "coid:sell-first")
    ]
    assert not await reopened.get_all_trade_logs()
    assert await reopened.finish_exit(held, intent, receipt, fills=parts)
    assert len(await reopened.get_all_trade_logs()) == 1
    assert check_database(Path(reopened.db_path)) == []


async def test_fractional_fills_survive_restart_and_small_decimal_context(sale):
    ledger, held, intent, receipt, parts = sale
    fills = (
        replace(
            parts[0], quantity=Decimal("0.01"), price=Decimal("0.5201"), fee=Decimal("0.000001")
        ),
        replace(
            parts[1], quantity=Decimal("1.99"), price=Decimal("0.7701"), fee=Decimal("0.009999")
        ),
    )
    with localcontext() as ctx:
        ctx.prec = 2
        ctx.traps[Inexact] = True
        assert await ledger.finish_exit(
            held, intent, replace(receipt, proceeds=Decimal("1.537700")), fills=fills
        )
    assert rows(ledger, "SELECT quantity,price,fee,is_taker FROM exit_fills ORDER BY fill_id") == [
        ("0.01", "0.5201", "0.000001", 1),
        ("1.99", "0.7701", "0.009999", 0),
    ]
    assert rows(ledger, "SELECT quantity,exit_order_id FROM positions") == [(2, None)]
    assert check_database(Path(ledger.db_path)) == []


async def test_legacy_detail_must_obey_book_precision_even_when_totals_match(sale):
    ledger, held, intent, receipt, parts = sale
    assert await ledger.finish_exit(held, intent, receipt, fills=parts)
    path = Path(ledger.db_path)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE exit_receipts SET fill_evidence='legacy'")
        db.execute(
            "UPDATE exit_fills SET price=CASE fill_id WHEN 'a' THEN '0.77001' ELSE '0.76999' END"
        )
    before = path.read_bytes()
    assert check_database(path) == ["exits"]
    assert path.read_bytes() == before


async def test_same_instant_cannot_be_split_by_rendering_it_in_another_zone(sale):
    ledger, _, intent, receipt, parts = sale
    saved = await ledger.get_exit_receipt(intent.client_id)
    saved.update(filled="1", proceeds="0.77", fees="0.005")
    first, second = parts
    stamp = datetime.fromisoformat(first.created)
    alias = stamp.astimezone(timezone(timedelta(hours=-7))).isoformat()
    with pytest.raises(ValueError):
        check_fills(saved, (first, replace(second, created=alias)), receipt)


async def test_mutable_evidence_cannot_change_during_the_transaction(sale):
    ledger, held, intent, receipt, parts = sale
    with pytest.raises(ValueError):
        await ledger.finish_exit(held, intent, receipt, fills=list(parts))
    assert rows(ledger, "SELECT state FROM exit_receipts") == [("pending",)]
