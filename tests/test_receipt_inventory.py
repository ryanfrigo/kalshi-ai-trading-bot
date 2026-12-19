"""A local order ID is necessary but does not establish the quantity still held."""
from dataclasses import replace
from pathlib import Path

import pytest

from tests.test_exit_intents import accepted, open_case, run
from tests.test_receipt_check import edit, inspect


def add_entry(path):
    edit(
        path,
        """
        INSERT INTO entry_receipts(position_id,client_order_id,market_id,side,
            requested_count,limit_cents,state,order_id,fill_count,average_price,average_fee)
        VALUES (1,'fictional-request','FICTION','YES',10,42,'filled',
                'fictional-purchase','10.00','0.40','0.01')
    """,
    )


@pytest.fixture
async def opened(tmp_path):
    path = tmp_path / "sample.db"
    case = await open_case(path)
    add_entry(path)
    assert inspect(path) == []
    return case


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE entry_receipts SET position_id=0",
        "UPDATE entry_receipts SET position_id=-1",
        "UPDATE entry_receipts SET market_id='OTHER'",
        "UPDATE entry_receipts SET side='NO'",
        "UPDATE entry_receipts SET average_price='0.400001'",
        "UPDATE entry_receipts SET state='partial',fill_count='9.99'",
        "UPDATE positions SET live=0",
        "UPDATE positions SET quantity=0",
        "UPDATE positions SET quantity=10.001",
        "UPDATE positions SET quantity=10.01",
        "UPDATE positions SET side='NO'",
        "UPDATE positions SET status='voided'",
        "UPDATE entry_receipts SET state='unfilled',fill_count='0',average_price=NULL,average_fee=NULL",
        "UPDATE entry_receipts SET state='rejected',order_id=NULL,fill_count=NULL,average_price=NULL,average_fee=NULL",
    ],
)
async def test_position_and_entry_evidence_must_agree(opened, change):
    path = Path(opened[0].db_path)
    edit(path, change)
    assert inspect(path) == ["entries"]


async def test_restore_cannot_assign_two_distinct_requests_to_one_position(opened):
    path = Path(opened[0].db_path)
    edit(path, "ALTER TABLE entry_receipts RENAME TO original")
    edit(path, "CREATE TABLE entry_receipts AS SELECT * FROM original")
    edit(path, "UPDATE entry_receipts SET order_id='other',client_order_id='second'")
    add_entry(path)
    assert inspect(path) == ["entries"]


async def test_a_later_position_in_the_same_market_is_independent(opened):
    db, first, _ = opened
    await db.update_position_status(first.id, "closed")
    replacement = replace(first, id=None, quantity=7, entry_price=0.33)
    second = await db.add_position(replacement)
    assert second and second != first.id
    assert inspect(Path(db.db_path)) == []


@pytest.mark.parametrize("state", ["unfilled", "rejected"])
async def test_a_documented_nonfill_can_have_a_voided_placeholder(opened, state):
    path = Path(opened[0].db_path)
    edit(path, "UPDATE positions SET status='voided', live=0")
    edit(
        path,
        """UPDATE entry_receipts SET state=?,order_id=?,fill_count=?,
            average_price=NULL,average_fee=NULL""",
        (state, "known" if state == "unfilled" else None, "0" if state == "unfilled" else None),
    )
    assert inspect(path) == []


async def test_a_tiny_six_decimal_entry_can_round_trip_through_a_real_column(opened):
    path = Path(opened[0].db_path)
    edit(path, "UPDATE entry_receipts SET average_price='0.000001'")
    edit(path, "UPDATE positions SET entry_price=0.000001")
    assert inspect(path) == []
    edit(path, "UPDATE positions SET entry_price=0.000001001")
    assert inspect(path) == ["entries"]


async def record_partials(case):
    db, pos, exchange = case
    for oid, sold in [("first", "2.25"), ("second", "1.50")]:
        exchange.send = lambda kw: accepted(
            kw, order_id=oid, fill_count=sold, remaining_count="0.00"
        )
        assert not await run((db, pos, exchange))
        [pos] = await db.get_open_live_positions()
    assert pos.quantity == 6.25
    return pos


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE exit_receipts SET starting_quantity='10.00' WHERE order_id='second'",
        "UPDATE exit_receipts SET starting_quantity='10.01' WHERE order_id='first'",
        "UPDATE exit_receipts SET starting_quantity='9.99' WHERE order_id='second'",
        "UPDATE exit_receipts SET market_id='OTHER' WHERE order_id='first'",
        "UPDATE exit_receipts SET side='NO' WHERE order_id='first'",
        "UPDATE exit_receipts SET entry_price=0.38 WHERE order_id='first'",
        "UPDATE exit_receipts SET entry_time='2025-01-01T00:00:00' WHERE order_id='first'",
        "UPDATE exit_receipts SET created_at='2020-01-01 00:00:00' WHERE order_id='second'",
        "UPDATE positions SET quantity=6.26",
        "UPDATE positions SET quantity=6.24",
        "UPDATE positions SET timestamp='2025-01-02T04:00:00'",
    ],
)
async def test_two_individually_valid_sales_cannot_spend_the_same_units(opened, change):
    path = Path(opened[0].db_path)
    await record_partials(opened)
    assert inspect(path) == []
    edit(path, change)
    assert inspect(path) == ["exits"]


async def test_even_a_superseded_position_cannot_have_overlapping_sales(opened):
    path = Path(opened[0].db_path)
    await record_partials(opened)
    edit(path, "DELETE FROM positions")
    assert inspect(path) == []
    edit(path, "UPDATE exit_receipts SET starting_quantity='8.00' WHERE order_id='second'")
    assert inspect(path) == ["exits"]


async def test_legacy_exit_series_without_an_entry_still_accounts_for_remaining_size(tmp_path):
    path = tmp_path / "legacy.db"
    case = await open_case(path)
    await record_partials(case)
    assert inspect(path) == []
    edit(path, "UPDATE exit_receipts SET starting_quantity='10.00' WHERE order_id='second'")
    assert inspect(path) == ["exits"]


async def test_interrupted_request_cannot_explain_a_sale_of_another_side_after_replacement(opened):
    path = Path(opened[0].db_path)
    assert await run(opened)
    edit(path, "DELETE FROM positions")
    assert inspect(path) == []
    edit(path, "UPDATE entry_receipts SET side='NO'")
    assert inspect(path) == ["exits"]


async def test_same_second_partial_and_empty_fills_are_independent_of_storage_order(opened):
    import itertools
    import sqlite3
    from contextlib import closing
    from decimal import Context, ROUND_UP, localcontext

    db, pos, _ = opened
    path = Path(db.db_path)
    # Both empty orders and two different partial sales share one timestamp.
    steps = [
        ("a", "10.00", "0", "0", None),
        ("b", "10.00", "2.25", "1.395", "0.03"),
        ("c", "7.75", "1.50", "0.93", "0.02"),
        ("d", "6.25", "0", "0", None),
    ]
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE entry_receipts SET created_at='2026-01-01 00:00:00'")
        conn.execute("UPDATE positions SET quantity=6.25,exit_request_id='ask-d'")
        for sequence in itertools.permutations(steps):
            with conn:
                conn.execute("DELETE FROM exit_receipts")
                for code, start, quantity, proceeds, fees in sequence:
                    conn.execute(
                        """
                        INSERT INTO exit_receipts(
                            client_order_id,position_id,market_id,side,entry_time,entry_price,
                            starting_quantity,requested_count,limit_cents,state,order_id,ioc,
                            filled,remaining,proceeds,fees,fill_evidence,created_at)
                        VALUES (?,1,'FICTION','YES',?,0.4,?,?,60,'terminal',?,1,?,'0',?,?,
                                'aggregate','2026-01-01 01:00:00')
                    """,
                        (
                            "ask-" + code,
                            pos.timestamp.isoformat(),
                            start,
                            start,
                            "sale-" + code,
                            quantity,
                            proceeds,
                            fees,
                        ),
                    )
            with localcontext(Context(prec=2, rounding=ROUND_UP)):
                assert inspect(path) == []
    # All individual equations still balance but a hundredth went missing.
    edit(
        path,
        """UPDATE exit_receipts SET starting_quantity='7.74',requested_count='7.74'
              WHERE client_order_id='ask-c'""",
    )
    assert inspect(path) == ["exits"]


async def test_a_smaller_open_position_needs_a_linked_exit(opened):
    path = Path(opened[0].db_path)
    edit(path, "UPDATE positions SET quantity=9.99")
    assert inspect(path) == ["entries"]


async def test_a_closed_position_can_be_replaced_by_a_newer_paper_placeholder(opened):
    db, pos, _ = opened
    assert await run(opened)
    path = Path(db.db_path)
    assert inspect(path) == []
    placeholder = replace(pos, id=None, live=False, quantity=4, entry_price=0.32)
    new_id = await db.add_position(placeholder)
    assert new_id and new_id != pos.id
    assert inspect(path) == []
