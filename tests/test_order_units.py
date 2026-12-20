"""A GET cannot resolve an order by silently dropping a contradictory unit."""

from copy import deepcopy
from decimal import Context, Decimal, Inexact, localcontext

import pytest

from kalshi_toolbox.agent.fill_review import review_orders
from kalshi_toolbox.agent.pending import apply_receipt
from kalshi_toolbox.utils.order_evidence import side_limit, verify_progress, verify_submission
from tests.test_order_post_retry import BODY, receipt
from tests.test_request_terms import acknowledged, both_must_hold, order, request
from tests.test_terminal_fills import decision, order as old_order

CONFLICTS = [
    {"initial_count": 4},
    {"initial_count": True},
    {"initial_count": "5e0"},
    {"remaining_count": "0.01"},
    {"remaining_count": False},
    {"remaining_count": 0.0},
    {"fill_count": 1},
    {"fill_count": True},
    {"fill_count": 1.25},
    {"fill_count": "1.250"},
    {"fill_count": None},
    {"no_price": 59},
    {"yes_price": 39},
    {"yes_price": "40"},
    {"no_price": 60.0},
    {"no_price": False},
    {"no_price_dollars": "0.60000"},
    {"yes_price_dollars": "0.400000", "yes_price": 40},
]


@pytest.mark.parametrize("fields", CONFLICTS)
def test_contradictory_get_cannot_close_a_request_or_confirm_a_saved_receipt(fields):
    original = request()
    found = order(**fields)
    before = deepcopy((original, found))
    both_must_hold(original, found)
    saved, change = apply_receipt(original, order())
    assert change
    rows, changes, skipped = review_orders([saved], None, set(), [found])
    assert rows == [saved] and not changes and skipped
    assert (original, found) == before


@pytest.mark.parametrize(
    "fields",
    [
        {"initial_count": 1.0},
        {"initial_count": True},
        {"fill_count": True},
        {"remaining_count": False},
        {"remaining_count": 1},
        {"fill_count": 0},
        {"fill_count": "0.99"},
        {"initial_count": 2},
        {"yes_price": 47},
        {"no_price": 53},
        {"no_price": "54"},
        {"yes_price_dollars": "0.46000"},
        {"no_price_dollars": "0.54000"},
    ],
)
def test_recovery_and_progress_both_require_consistency(fields):
    changed = receipt(**fields)
    with pytest.raises(ValueError):
        verify_submission(changed, BODY)
    for first, second in ((changed, receipt()), (receipt(), changed)):
        with pytest.raises(ValueError):
            verify_progress(first, second, Decimal(1), Decimal(1), "yes")


@pytest.mark.parametrize(
    "fields",
    [
        {"fill_count": 2},
        {"initial_count": 11},
        {"remaining_count": 1},
        {"yes_price": 40},
        {"no_price": 60},
        {"yes_price_dollars": "0.4", "no_price": 61},
    ],
)
def test_a_quantity_only_review_cannot_drop_extra_terms(fields):
    row = decision()
    proof = old_order(**fields)
    out, changes, skipped = review_orders([row], None, set(), [proof])
    assert out == [row] and not changes and skipped


@pytest.mark.parametrize("name", ["initial_count", "remaining_count", "fill_count"])
def test_legacy_count_is_no_substitute_for_a_fixed_point_field(name):
    proof = old_order()
    proof[name] = proof.pop(name + "_fp")
    out, changes, skipped = review_orders([decision()], None, set(), [proof])
    assert out == [decision()] and not changes and skipped


@pytest.mark.parametrize("side", ["yes", "no"])
def test_a_second_leg_must_agree_even_when_the_first_is_clean(side):
    with pytest.raises(ValueError):
        side_limit(
            {"yes_price_dollars": "0.3345", "no_price_dollars": "0.6655", "no_price": 67}, side
        )
    with pytest.raises(ValueError):
        side_limit({"yes_price_dollars": "0.33451", "no_price_dollars": "0.66549"}, side)


def test_corroborating_aliases_preserve_the_canonical_snapshot_and_replay():
    original = request()
    proof = order(initial_count=5, remaining_count=0, fill_count="1.25", yes_price=40, no_price=60)
    saved, change = apply_receipt(original, order())
    assert change
    with localcontext(Context(prec=1, traps=[Inexact])):
        assert apply_receipt(original, proof) == (saved, change)
        updated, changes, skipped = review_orders([acknowledged(original)], None, set(), [proof])
        assert updated == [saved] and changes and not skipped
        assert review_orders(updated, None, set(), [proof]) == (updated, [], [])
        verify_submission(
            receipt(
                fill_count=1, remaining_count="0", initial_count="1.00", yes_price=46, no_price=54
            ),
            BODY,
        )
        assert side_limit(
            {"no_price_dollars": "0.6655", "yes_price_dollars": "0.3345"}, "no"
        ) == Decimal("0.6655")


def test_legacy_order_without_optional_fields_stays_reviewable():
    proof = old_order()
    del proof["remaining_count_fp"], proof["initial_count_fp"]
    rows, changes, skipped = review_orders([decision()], None, set(), [proof])
    assert rows[0]["count"] == 2.5 and changes and not skipped
