"""No inference about an order from its disappearance or a partial fill page."""
from copy import deepcopy

import pytest

from kalshi_toolbox.agent.journal import reconcile_fills


def decision(**kw):
    row = dict(
        ticker="FIX-1",
        action="buy",
        side="yes",
        price=0.4,
        count=10,
        order_id="ord",
        client_order_id="req",
    )
    return dict(row, **kw)


def order(**kw):
    row = dict(
        ticker="FIX-1",
        order_id="ord",
        client_order_id="req",
        status="canceled",
        book_side="bid",
        fill_count_fp="2.50",
        initial_count_fp="10",
        remaining_count_fp="0",
    )
    return dict(row, **kw)


def part(**kw):
    return dict(
        dict(fill_id="part-1", order_id="ord", ticker="FIX-1", outcome_side="yes", count_fp="2.50"),
        **kw,
    )


@pytest.mark.parametrize("fills", [[], [part()], [part(count_fp="0")], [part(count_fp="1.10")]])
def test_empty_or_partial_lists_have_no_authority(fills):
    records = [decision()]
    assert reconcile_fills(records, fills, set()) == (records, [])


def reconcile(records, orders, fills=None, resting=None):
    backup = deepcopy((records, orders, fills))
    out = reconcile_fills(records, fills, resting or set(), terminal_orders=orders)
    assert backup == (records, orders, fills)
    return out


def test_repeated_exact_fill_is_one_fill_and_frozen_receipt_survives_second_pass():
    ((first,), changes) = reconcile([decision()], [order()], [part(), part()])
    assert first["count"] == 2.5 and first["original_count"] == 10 and len(changes) == 1
    assert first["terminal_receipt"]["fill_count_fp"] == "2.5"
    assert reconcile([first], [order(fill_count_fp="2.5")], [part()]) == ([first], [])
    assert reconcile([first], [order(fill_count_fp="0")], []) == ([first], [])


@pytest.mark.parametrize(
    "fills",
    [
        [],
        [part(count_fp="2.49")],
        [part(count_fp="2.51")],
        [part(), part(count_fp="0.10")],
        [part(), part(ticker="OTHER")],
        [part(), part(order_id="other")],
        [part(), part(fee_cost="0.11")],
        [part(client_order_id="other")],
        [part(subaccount_number=2)],
        [part(exchange_index=1)],
        [part(ticker="OTHER")],
        [part(book_side="ask")],
        [part(outcome_side="no")],
        [part(count_fp="2.500")],
        [part(count_fp=2.5)],
        [part(count=2)],
        [part(fill_id=" ")],
        [part(), part(fill_id="new", count_fp="0")],
        [part(), None],
        [part(), {}],
    ],
)
def test_export_must_corroborate_receipt_when_supplied(fills):
    assert reconcile([decision()], [order()], fills) == ([decision()], [])


@pytest.mark.parametrize(
    "row",
    [
        order(ticker="OTHER"),
        order(order_id="other"),
        order(client_order_id="else"),
        order(subaccount=1),
        order(exchange_index=1),
        order(book_side="ask"),
        order(initial_count_fp="11"),
        order(status="resting"),
        order(remaining_count_fp="1"),
        order(fill_count_fp="10.1"),
        order(fill_count_fp="bogus"),
        order(status="executed", fill_count_fp="0"),
        order(status="expired", fill_count_fp="0", taker_fees_dollars="0.01"),
        order(fill_count_fp="0", maker_fees_dollars="0.01"),
    ],
)
def test_order_identity_status_and_scope(row):
    assert reconcile([decision()], [row]) == ([decision()], [])


@pytest.mark.parametrize(
    "extra",
    [
        {"status": "pending"},
        {"order_outcome": "outcome_unknown"},
        {"submission_route": "simulation"},
        {"subaccount": 1},
        {"exchange_index": 1},
        {"count": True},
        {"status": "rejected"},
        {"outcome": {}},
        {"voided": True},
        {"count": 0},
        {"client_order_id": None},
    ],
)
def test_protected_journal_rows_remain_untouched(extra):
    rows = [decision(**extra)]
    assert reconcile(rows, [order()]) == (rows, [])


def test_clashing_order_and_request_identifiers_across_sources():
    other = decision(client_order_id="other")
    rows = [decision(), other]
    assert reconcile(rows, [order()]) == (rows, [])
    rows = [decision(), decision(order_id="other")]
    assert reconcile(rows, [order()]) == (rows, [])
    for collision in [
        order(client_order_id="other"),
        order(order_id="other"),
        order(fill_count_fp="4"),
    ]:
        assert reconcile([decision()], [order(), collision]) == ([decision()], [])
    rows = [decision(), decision(order_id="other", client_order_id="q")]
    another = order(order_id="other")
    assert reconcile(rows, [order(), another]) == (rows, [])
    a = order(client_order_id="q")
    b = order(order_id="other", client_order_id="q")
    for batch in ([order(), a, b], [a, order(), b], [b, a, order()]):
        assert reconcile(rows, batch) == (rows, [])


def test_a_full_fill_gets_a_receipt_before_a_later_void_can_erase_it():
    full = order(fill_count_fp="10.00", status="executed")
    ((confirmed,), changes) = reconcile([decision()], [full])
    assert changes and confirmed["terminal_receipt"]["fill_count_fp"] == "10"
    assert confirmed["count"] == 10 and "original_count" not in confirmed
    for altered in [order(fill_count_fp="0"), order(), order(status="expired", fill_count_fp="10")]:
        assert reconcile([confirmed], [altered]) == ([confirmed], [])
    assert reconcile([confirmed], [full]) == ([confirmed], [])


def test_resting_always_blocks_even_an_apparently_terminal_fill():
    rows = [decision()]
    assert reconcile(rows, [order()], [part()], {"ord"}) == (rows, [])


def test_bad_receipt_does_not_block_a_clean_unrelated_claim():
    rows = [decision(), decision(order_id="second", client_order_id="req2")]
    receipts = [
        order(ticker="wrong"),
        order(order_id="second", client_order_id="req2", fill_count_fp="0"),
    ]
    result, changes = reconcile(rows, receipts)
    assert result[0] == rows[0] and result[1]["voided"]
    assert len(changes) == 1 and changes[0]["order_id"] == "second"
