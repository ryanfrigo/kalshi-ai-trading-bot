"""Fictional shared-account records with a correct ID but contradictory claims."""

from copy import deepcopy

import pytest

from kalshi_toolbox.agent.attribution import review_sources
from kalshi_toolbox.agent.fill_review import review_orders
from kalshi_toolbox.agent.learnings import reconcile_outcomes, unassigned_settlements
from kalshi_toolbox.agent.pending import apply_receipt
from kalshi_toolbox.agent.submissions import SubmissionHold, validate_claims
from tests.test_request_terms import acknowledged, order, request
from tests.test_shared_settlements import BUY, RAW

FILL = dict(
    fill_id="part", ticker=BUY["ticker"], order_id=BUY["order_id"], book_side="bid", count_fp="0.25"
)


@pytest.mark.parametrize(
    "change",
    [
        {"market_ticker": "ELSEWHERE"},
        {"market_ticker": None},
        {"outcome_side": "no"},
        {"book_side": "ask"},
        {"book_side": []},
        {"book_side": "bid", "outcome_side": "no"},
        {"status_code": 409},
        {"status_code": 206},
        {"status_code": 200.0},
        {"success": False},
        {"error": "sensitive detail"},
        {"empty_body": True},
    ],
)
def test_conflicting_journal_row_cannot_link_a_fill_or_claim_settlement(change):
    row = dict(BUY, submission_route="cli", **change)
    before = deepcopy(row)
    result = review_sources([FILL], [row], [], totals=True)
    assert result == {
        "observed": ["conflict"],
        "issues": ["conflict"],
        "review_required": True,
        "orders": {"conflict": 1},
        "journal_routes": {},
    }
    assert reconcile_outcomes([row], [RAW]) == ([before], 0)
    assert unassigned_settlements([row], [RAW]) == 1
    for allow_open in (True, False):
        with pytest.raises(SubmissionHold, match="journal_conflict"):
            validate_claims([row], allow_open=allow_open)
    assert row == before


@pytest.mark.parametrize(
    "change",
    [
        {"market_ticker": "ELSEWHERE"},
        {"outcome_side": "yes"},
        {"book_side": "bid"},
        {"book_side": {}},
        {"status_code": 500},
        {"success": False},
        {"error": "sensitive detail"},
        {"empty_body": 1},
    ],
)
def test_receipt_cannot_repair_a_contradictory_claim(change):
    pending = request(**change)
    expected = deepcopy(pending)
    assert apply_receipt(pending, order()) == (expected, "")
    row = acknowledged(pending)
    rows, changes, _ = review_orders([row], None, set(), [order()])
    assert not changes and rows == [acknowledged(expected)]


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"status_code": 200},
        {"success": True, "status_code": 201},
        {"book_side": "bid", "outcome_side": "yes", "market_ticker": BUY["ticker"]},
    ],
)
def test_consistent_aliases_and_legacy_decisions_keep_their_links(change):
    row = dict(BUY, **change)
    result = review_sources([FILL], [row], [])
    assert not result["review_required"] and result["observed"] == ["journal_linked"]
    assert reconcile_outcomes([row], [RAW])[1] == 1
    validate_claims([row], allow_open=True)


@pytest.mark.parametrize(
    "case", ["duplicate_order", "duplicate_request", "two_rejections", "owner_collision"]
)
def test_conflict_elsewhere_in_supplied_journal_does_not_relabel_unrelated_fills(case):
    row = dict(BUY, order_id="other", client_order_id="second", ticker="OTHER")
    manual = []
    if case == "duplicate_order":
        rows = [row, dict(row, client_order_id="third")]
    elif case == "duplicate_request":
        rows = [row, dict(row, order_id="third")]
    elif case == "two_rejections":
        rejected = request(status="rejected", order_outcome="rejected", voided=True)
        rows = [rejected, dict(rejected)]
    else:
        manual = [{"order_id": row["order_id"]}]
        rows = [row]
    for records in (rows, rows[::-1]):
        result = review_sources([FILL], [BUY, *records], manual, totals=True)
        assert result["review_required"] and "conflict" in result["issues"]
        assert result["observed"] == ["journal_linked"]
        assert result["orders"] == {"journal_linked": 1}
        assert result["journal_routes"] == {"unrecorded": 1}


def test_sparse_pending_marker_keeps_its_hold_and_cannot_be_consumed():
    row = dict(ticker="CASE", status="pending", action="buy", client_order_id="request")
    validate_claims([row], allow_open=False)
    assert apply_receipt(row, order()) == (row, "")
    with pytest.raises(SubmissionHold, match="journal_conflict"):
        validate_claims([dict(row, book_side="bid")], allow_open=False)
