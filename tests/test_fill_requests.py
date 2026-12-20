"""One supplied request cannot reconcile multiple exchange orders."""

from copy import deepcopy
from itertools import permutations

import pytest

from kalshi_toolbox.agent.fill_review import review_orders
from kalshi_toolbox.agent.journal import reconcile_fills
from tests.test_terminal_fills import decision, order, part


def check(records, receipts, fills, held, changed=(), resting=frozenset()):
    before = deepcopy((records, receipts, fills))
    output, changes, skips = review_orders(records, fills, resting, receipts)
    assert reconcile_fills(records, fills, resting, terminal_orders=receipts) == (output, changes)
    assert before == (records, receipts, fills)
    assert {row["order_id"] for row in skips} == set(held)
    assert {row["order_id"] for row in changes} == set(changed)
    for original, result in zip(records, output, strict=True):
        if original.get("order_id") not in changed:
            assert original == result
        else:
            assert result["count"] == 2.5 and result["original_count"] == 10
    return output


def legacy():
    row = decision()
    del row["client_order_id"]
    return row


@pytest.mark.parametrize("candidate", [decision(), legacy()])
@pytest.mark.parametrize("other_market", ["FIX-1", "ANOTHER"])
@pytest.mark.parametrize("resting", [set(), {"unknown"}])
def test_conflicting_fill_outside_order_batch_still_counts(candidate, other_market, resting):
    outside = part(fill_id="other", order_id="unknown", client_order_id="req", ticker=other_market)
    for fills in permutations([part(), outside]):
        check([candidate], [order()], list(fills), {"ord"}, resting=resting)


def test_same_request_in_two_fills_blocks_both_but_preserves_a_clean_claim():
    records = [
        decision(),
        decision(order_id="other", client_order_id="another"),
        decision(order_id="ok", client_order_id="safe"),
    ]
    receipts = [
        order(),
        order(order_id="other", client_order_id="another"),
        order(order_id="ok", client_order_id="safe"),
    ]
    rows = [
        part(client_order_id="req"),
        part(fill_id="f2", order_id="other", client_order_id="req"),
        part(fill_id="f3", order_id="ok", client_order_id="safe"),
    ]
    for fills in permutations(rows):
        check(records, receipts, list(fills), {"ord", "other"}, {"ok"})


def test_request_conflict_must_be_checked_before_discarding_duplicate_fill_ids():
    first = part(fill_id="dupe", order_id="orphan", client_order_id="other")
    second = dict(first, client_order_id="req")
    for fills in permutations([part(), first, second]):
        check([decision()], [order()], list(fills), {"ord"})


def test_external_receipt_claims_a_request_even_without_the_corresponding_fill():
    for receipts in permutations([order(), order(order_id="other")]):
        check([decision()], list(receipts), [part()], {"ord"})


@pytest.mark.parametrize(
    "held",
    [
        {"status": "pending"},
        {"status": "rejected"},
        {"voided": True},
        {"order_outcome": "outcome_unknown"},
        {"outcome": {"won": True}},
        {"submission_route": "simulation"},
    ],
)
@pytest.mark.parametrize("other", [None, "external"])
def test_request_in_an_inactive_journal_row_cannot_be_absorbed_by_a_legacy_record(held, other):
    records = [legacy(), decision(order_id=other, **held)]
    check(records, [order()], [part()], {"ord"})


@pytest.mark.parametrize("claimed", [True, False])
def test_matching_split_fills_and_unrelated_evidence_are_safe_to_replay(claimed):
    base = {"client_order_id": "req"} if claimed else {}
    records = [decision() if claimed else legacy()]
    first = part(count_fp="1.25", **base)
    second = part(fill_id="id2", count_fp="1.25")
    # An order ID is never a request ID and vice versa.
    outside = part(fill_id="id3", order_id="req", client_order_id="ord")
    fills = [outside, first, second, dict(first)]
    saved = check(records, [order()], fills, set(), {"ord"})
    assert check(saved, [order()], fills, set()) == saved


@pytest.mark.parametrize("identifier", [False, [], 44, "bad id", {}])
@pytest.mark.parametrize("source", ["orders", "fills"])
def test_bad_optional_reference_only_blocks_the_identified_order(identifier, source):
    records = [decision(), decision(order_id="ok", client_order_id="safe")]
    receipts = [order(), order(order_id="ok", client_order_id="safe")]
    fills = [part(), part(fill_id="f3", order_id="ok", client_order_id="safe")]
    batch = receipts if source == "orders" else fills
    batch[0]["client_order_id"] = identifier
    check(records, receipts, fills, {"ord"}, {"ok"})


def test_missing_order_id_still_blocks_the_entire_batch():
    records = [decision(), decision(order_id="ok", client_order_id="safe")]
    receipts = [order(), order(order_id="ok", client_order_id="safe")]
    fills = [part(), part(fill_id="f3", order_id="ok", client_order_id="safe")]
    check(records, receipts, fills + [part(fill_id="unlocated", order_id=None)], {"ord", "ok"})
