"""No price, fee or role mismatch should silently confirm a shared-account claim."""

from copy import deepcopy
from decimal import Context, Inexact, localcontext
from itertools import product

import pytest

from kalshi_toolbox.agent.attribution import review_sources
from kalshi_toolbox.agent.fill_review import review_orders
from kalshi_toolbox.agent.pending import apply_receipt
from tests.test_request_terms import request, order, acknowledged


def case(side="no", action="buy"):
    buy = action == "buy"
    book = "bid" if buy == (side == "yes") else "ask"
    prices = ("0.47", "0.52") if buy else ("0.66", "0.71")
    other = ("0.53", "0.48") if buy else ("0.34", "0.29")
    rec = request(side=side, action=action)
    receipt = order(
        book_side=book,
        yes_price_dollars="0.60" if side == "yes" else "0.40",
        no_price_dollars="0.40" if side == "yes" else "0.60",
        maker_fill_cost_dollars="0.235" if buy else "0",
        taker_fill_cost_dollars="0.39" if buy else "0",
        maker_fees_dollars="0.001",
        taker_fees_dollars="0.0075",
    )
    if not buy:
        receipt["average_fill_price"] = "0.69" if side == "yes" else "0.31"
    parts = [
        dict(
            ticker="CASE",
            order_id="order",
            client_order_id="request",
            book_side=book,
            fill_id=f"f{n}",
            trade_id=f"f{n}",
            count_fp=count,
            yes_price_dollars=prices[n] if side == "yes" else other[n],
            fee_cost=fee,
            is_taker=bool(n),
        )
        for n, (count, fee) in enumerate([("0.50", "0.001"), ("0.75", "0.0075")])
    ]
    return rec, receipt, parts


def assess(rec, receipt, parts, *, match):
    before = deepcopy((rec, receipt, parts))
    ack = acknowledged(rec)
    confirmed, result = apply_receipt(rec, receipt)
    assert result and confirmed["count"] == 1.25
    revised, changes, skips = review_orders([ack], parts, set(), [receipt])
    report = review_sources(parts, [confirmed], [], totals=True)
    assert before == (rec, receipt, parts)
    if match:
        assert revised == [confirmed] and changes and not skips
        assert not report["review_required"] and report["orders"] == {"journal_linked": 1}
        assert review_orders([confirmed], parts, set(), [receipt]) == ([confirmed], [], [])
    else:
        assert revised == [ack] and not changes and skips
        assert report["review_required"] and report["orders"] == {"conflict": 1}
        assert report["journal_routes"] == {}
        assert review_orders([confirmed], parts, set(), [receipt])[2]


@pytest.mark.parametrize("side", ["yes", "no"])
@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize(
    "fault", ["price", "fee", "roles", "sum", "valid", "missing role", "opposite only"]
)
def test_complete_execution_checks_use_paid_side_and_exact_totals(side, action, fault):
    rec, receipt, parts = case(side, action)
    if fault == "price":
        parts[1]["yes_price_dollars"] = "0.5210" if action == "buy" else "0.3500"
    elif fault == "fee":
        parts[0]["fee_cost"] = "0.001001"
    elif fault == "roles":
        for row in parts:
            row["is_taker"] = not row["is_taker"]
    elif fault == "sum":
        parts[0]["fee_cost"] = "0.001001"
        parts[1]["fee_cost"] = "0.007499"
    elif fault == "missing role":
        for row in parts:
            del row["is_taker"]
    elif fault == "opposite only":
        for row in parts:
            row["no_price_dollars"] = f"0.{100-int(row.pop('yes_price_dollars')[2:]):02d}"
    with localcontext(Context(prec=2, traps=[Inexact])):
        assess(rec, receipt, parts, match=fault in {"valid", "missing role", "opposite only"})


@pytest.mark.parametrize("side", ["yes", "no"])
@pytest.mark.parametrize("action", ["buy", "sell"])
def test_an_order_average_within_the_limit_cannot_hide_a_worse_execution(side, action):
    rec, receipt, parts = case(side, action)
    if action == "buy":
        # 0.50 at 0.62 plus 0.75 at 0.42 still costs 0.625 in total.
        ticks = [62, 42]
        receipt.update(maker_fill_cost_dollars="0.31", taker_fill_cost_dollars="0.315")
    else:
        # 0.50 at 0.57 plus 0.75 at 0.77 still averages 0.69.
        ticks = [57, 77]
    for price, row in zip(ticks, parts):
        row["yes_price_dollars"] = f"0.{price if side=='yes' else 100-price:02d}"
    assess(rec, receipt, parts, match=False)
    # An open order has no final cost or quantity to compare yet.
    for sample in [parts, parts[:1]]:
        assert review_sources(sample, [acknowledged(rec)], [])["observed"] == ["conflict"]


@pytest.mark.parametrize(
    "partial,ok",
    [
        ({}, True),
        ({"fee_cost": "0.01"}, False),
        ({"fee_cost": "0.001001"}, False),
        ({"is_taker": True}, True),
        ({"yes_price_dollars": "0.40"}, True),
        ({"yes_price_dollars": "0.85"}, False),
        ({"yes_price_dollars": "0.38"}, False),
    ],
)
def test_partial_attribution_excludes_impossible_unseen_remainders(partial, ok):
    rec, receipt, parts = case()
    if "yes_price_dollars" in partial:
        # Remove role to isolate total cost feasibility. 0.60 for the first
        # half leaves 0.325 for the remaining 0.75, which is possible.
        parts[0].pop("is_taker")
    partial_row = dict(parts[0], **partial)
    confirmed, _ = apply_receipt(rec, receipt)
    report = review_sources([partial_row], [confirmed], [])
    assert report["observed"] == (["journal_linked"] if ok else ["conflict"])
    # Reconciliation requires every fill even when a subset is consistent.
    assert review_orders([acknowledged(rec)], [partial_row], set(), [receipt])[2]


@pytest.mark.parametrize("field", ["price", "fee"])
def test_only_count_parts_that_supply_evidence_and_never_impute_a_missing_fee_or_price(field):
    rec, receipt, parts = case()
    del parts[0]["yes_price_dollars" if field == "price" else "fee_cost"]
    assess(rec, receipt, parts, match=True)
    if field == "price":
        parts[1]["yes_price_dollars"] = "0.47"  # 0.3975 paid, more than taker cash
    else:
        parts[1]["fee_cost"] = "0.008"
    assess(rec, receipt, parts, match=False)


@pytest.mark.parametrize(
    "field",
    [
        "is_taker",
        "fee_cost",
        "yes_price_dollars",
        "created_time",
        "trade_id",
        "ts",
        "error",
        "success",
        "count",
    ],
)
def test_corrupt_supplied_evidence_cannot_corroborate_terminal_terms(field):
    rec, receipt, parts = case()
    parts[0][field] = None
    ack = acknowledged(rec)
    records, changes, skipped = review_orders([ack], parts, set(), [receipt])
    assert skipped and not changes and records == [ack]


def test_different_limits_for_different_orders_do_not_contaminate_each_other():
    rec, receipt, parts = case()
    other = [
        dict(
            part,
            fill_id="x" + part["fill_id"],
            trade_id="x" + part["fill_id"],
            order_id="sibling",
            client_order_id="sibling",
        )
        for part in parts
    ]
    sibling = request(client_order_id="sibling")
    saved = dict(receipt, client_order_id="sibling", order_id="sibling")
    first, second = acknowledged(rec), dict(acknowledged(sibling), order_id="sibling")
    parts[0]["fee_cost"] = "0.03"
    updated, changes, skips = review_orders([first, second], parts + other, set(), [receipt, saved])
    assert updated[0] == first and updated[1]["count"] == 1.25
    assert [v["order_id"] for v in changes] == ["sibling"]
    assert [v["order_id"] for v in skips] == ["order"]


def test_a_complete_buy_can_have_a_nonterminating_average():
    rec, receipt, parts = case()
    receipt.update(fill_count_fp="1.50", taker_fill_cost_dollars="0.51")
    parts[1].update(count_fp="1.00", yes_price_dollars="0.49")
    # Total cost 0.745 for 1.50. Never compare against the display float.
    confirmed, _ = apply_receipt(rec, receipt)
    assert confirmed["count"] == 1.50
    assert review_sources(parts, [confirmed], [])["observed"] == ["journal_linked"]
    updated, changes, skips = review_orders([acknowledged(rec)], parts, set(), [receipt])
    assert changes and not skips and updated == [confirmed]


@pytest.mark.parametrize("field", ["fee", "price", "no maker", "wrong residual"])
def test_missing_taker_detail_cannot_erase_a_known_maker_contradiction(field):
    rec, receipt, parts = case()
    if field == "fee":
        del parts[1]["fee_cost"]
        parts[0]["fee_cost"] = "0.000999"
    elif field == "price":
        del parts[1]["yes_price_dollars"]
        parts[0]["yes_price_dollars"] = "0.5400"
    elif field == "no maker":
        for row in parts:
            row["is_taker"] = True
            del row["fee_cost"]
            del row["yes_price_dollars"]
    else:
        for row in parts:
            del row["yes_price_dollars"]
        # The average still fits, but the known maker quantity cannot cost this much.
        receipt.update(maker_fill_cost_dollars="0.31", taker_fill_cost_dollars="0.315")
    assess(rec, receipt, parts, match=False)


def test_an_unseen_role_is_not_an_assigned_trade():
    rec, receipt, parts = case()
    del parts[0]["is_taker"]
    del parts[0]["fee_cost"]
    del parts[1]["yes_price_dollars"]
    assess(rec, receipt, parts, match=True)


@pytest.mark.parametrize("side", ["yes", "no"])
@pytest.mark.parametrize("action", ["buy", "sell"])
def test_consistent_parts_stay_possible_with_every_subset_of_optional_fields(side, action):
    rec, receipt, source = case(side, action)
    confirmed, _ = apply_receipt(rec, receipt)
    for omitted in product((False, True), repeat=6):
        parts = deepcopy(source)
        for skip, (part, key) in zip(
            omitted, product(parts, ("yes_price_dollars", "fee_cost", "is_taker"))
        ):
            if skip:
                del part[key]
        for window in (parts[:1], parts[1:], parts):
            report = review_sources(window, [confirmed], [])
            assert report["observed"] == ["journal_linked"], (omitted, window)
