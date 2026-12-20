"""Private strategy estimates must not absorb unexplained account settlements."""

from copy import deepcopy

import pytest

from kalshi_toolbox.agent.learnings import (
    calibration_table,
    reconcile_outcomes,
    unassigned_settlements,
)
from kalshi_toolbox.agent.policy import build_settled_records
from kalshi_toolbox.agent.settle import settlement_pnl, summarize_settlements
from kalshi_toolbox.utils.records import RecordError

BUY = {
    "ticker": "FICTITIOUS",
    "order_id": "order-a",
    "side": "yes",
    "action": "buy",
    "price": 0.25,
    "count": 2.5,
    "est_prob": 0.75,
    "outcome": None,
}
RAW = {
    "ticker": "FICTITIOUS",
    "market_result": "yes",
    "yes_count_fp": "2.50",
    "no_count_fp": "0.00",
    "yes_total_cost_dollars": "0.625000",
    "no_total_cost_dollars": "0",
    "fee_cost": "0.025000",
    "revenue_dollars": "2.50",
}
SETTLED = settlement_pnl(RAW)


def test_exact_single_order_match_includes_fees_and_is_idempotent():
    updated, n = reconcile_outcomes([BUY], [RAW, RAW])
    assert n == 1 and updated[0]["outcome"] == {
        "won": True,
        "pnl": 1.85,
        "pnl_source": "position_match",
        "settled_time": None,
    }
    assert unassigned_settlements(updated, [SETTLED]) == 0
    assert reconcile_outcomes(updated, [RAW]) == (updated, 0)


def test_precise_net_survives_single_and_multiple_allocations():
    from decimal import Decimal

    raw = dict(RAW, fee_cost="0.025001")
    for journal in ([BUY], [dict(BUY, count=1), dict(BUY, count=1.5, order_id="other")]):
        records, n = reconcile_outcomes(journal, [raw])
        assert n == len(journal)
        assert sum(Decimal(str(r["outcome"]["pnl"])) for r in records) == Decimal("1.849999")


@pytest.mark.parametrize(
    "raw",
    [
        {"yes_count_fp": "3.50", "yes_total_cost_dollars": "0.875", "revenue_dollars": "3.50"},
        {"yes_count_fp": "2.00", "yes_total_cost_dollars": "0.50", "revenue_dollars": "2.00"},
        {"yes_total_cost_dollars": "0.625001"},
        {"yes_total_cost_dollars": "0.624999"},
        {"yes_total_cost_dollars": "0.375", "no_total_cost_dollars": "0.25", "no_count_fp": "0.50"},
    ],
)
def test_same_side_does_not_explain_other_lots_or_an_exit(raw):
    position = settlement_pnl(dict(RAW, **raw))
    journal = deepcopy([BUY])
    updated, n = reconcile_outcomes(journal, [position])
    assert n == 0 and updated == journal == [BUY]
    assert unassigned_settlements(updated, [position]) == 1
    whole = build_settled_records(journal, [position, position])
    outcomes = [r for r in whole if r["outcome"]]
    if position.get("mixed_sides"):
        assert outcomes == []
        summary = summarize_settlements([position])
        assert summary["pnl"] == position["pnl"] and summary["binary_n"] == 0
    else:
        assert len(outcomes) == 1 and outcomes[0]["source"] == "settlement"
        assert outcomes[0]["outcome"]["pnl"] == position["pnl"]
    assert calibration_table(whole) == []


@pytest.mark.parametrize(
    "change",
    [
        {"order_id": None},
        {"order_id": " "},
        {"submission_route": "simulation"},
        {"submission_route": "arbitrary text"},
        {"side": "no"},
        {"price": None},
        {"price": "NaN"},
        {"count": 2.5001},
        {"action": None},
        {"status": "pending"},
    ],
)
def test_missing_or_unresolved_buy_evidence_requires_review(change):
    rows = [dict(BUY, **change)]
    assert reconcile_outcomes(rows, [SETTLED]) == (rows, 0)
    assert unassigned_settlements(rows, [SETTLED]) == 1


def test_pending_same_ticker_and_reused_id_do_not_authorize_attribution():
    for extra in [
        dict(BUY, order_id=None, status="pending"),
        dict(BUY, ticker="OTHER"),
        dict(BUY, order_id="order-b", action="sell"),
    ]:
        rows = [BUY, extra]
        assert reconcile_outcomes(rows, [SETTLED]) == (rows, 0)
        assert unassigned_settlements(rows, [SETTLED, SETTLED]) == 1
    # A void marker without the zero-fill receipt no longer exempts a claim.
    assert unassigned_settlements([dict(BUY, voided=True)], [SETTLED]) == 1
    assert unassigned_settlements([], [SETTLED]) == 0


def test_conflicting_settlements_fail_without_changing_persisted_outcomes():
    old = dict(BUY, outcome={"won": False, "pnl": -0.25})
    before = deepcopy(old)
    assert reconcile_outcomes([old], [SETTLED]) == ([before], 0)
    with pytest.raises(RecordError, match="Conflicting settlements"):
        reconcile_outcomes([old], [SETTLED, dict(SETTLED, pnl=1.7)])
    assert old == before


@pytest.mark.parametrize(
    "change",
    [
        {"order_outcome": "outcome_unknown"},
        {"order_outcome": "rejected"},
        {"status": "rejected"},
        {"terminal_receipt": {"fill_count_fp": "1", "status": "canceled"}},
        {"terminal_receipt": {"fill_count_fp": "2.5", "status": "resting"}},
        {"original_count": 2},
    ],
)
def test_balancing_position_does_not_repair_a_conflicting_journal(change):
    rows = [dict(BUY, **change)]
    before = deepcopy(rows)
    assert reconcile_outcomes(rows, [SETTLED]) == (before, 0)
    assert unassigned_settlements(rows, [SETTLED]) == 1
    assert rows == before
