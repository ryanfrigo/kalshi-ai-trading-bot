"""Settlement attribution must account for every competing buy claim, even a void."""

from copy import deepcopy

import pytest

from kalshi_toolbox.agent.edge import edge_report
from kalshi_toolbox.agent.learnings import reconcile_outcomes, unassigned_settlements
from kalshi_toolbox.agent.outcome_review import disputed_outcomes
from kalshi_toolbox.agent.pending import apply_receipt
from kalshi_toolbox.agent.policy import build_settled_records
from kalshi_toolbox.agent.settle import settlement_pnl
from tests.test_request_terms import order, request


BUY = dict(
    ticker="CASE",
    order_id="real-order",
    client_order_id="first-request",
    side="no",
    action="buy",
    price=0.5,
    count=2,
    est_prob=0.4,
    outcome=None,
    ts="2026-01-01T00:00:00Z",
)
RAW = dict(
    ticker="CASE",
    event_ticker="SAMPLE",
    no_count_fp="2.00",
    yes_count_fp="0",
    no_total_cost_dollars="1.00",
    yes_total_cost_dollars="0",
    revenue_dollars="0",
    market_result="yes",
    fee_cost="0.01",
    settled_time="2026-01-02T00:00:00Z",
)
PAID = settlement_pnl(RAW)


def zero():
    row, changed = apply_receipt(request(), order(fill_count_fp="0", taker_fill_cost_dollars="0"))
    assert changed and row["voided"] is True
    return row


def refused():
    return request(status="rejected", order_outcome="rejected", voided=True)


def legacy():
    return dict(
        BUY,
        order_id="other",
        client_order_id="second",
        voided=True,
        terminal_receipt=dict(status="canceled", fill_count_fp="0"),
    )


def review(extra):
    rows = [deepcopy(BUY), extra]
    before = deepcopy(rows)
    records, n = reconcile_outcomes(rows, [PAID])
    assert records == before == rows and n == 0
    assert unassigned_settlements(records, [PAID, PAID]) == 1
    # Even previously saved exact-looking results must be rechecked.
    scored, _ = reconcile_outcomes([BUY], [PAID])
    stale = [scored[0], extra]
    assert 0 in disputed_outcomes(stale, [PAID])
    sample = edge_report(stale, "2026-01-03", settlements=[PAID])
    assert sample["n_scored"] == 0 and sample["settled_cash"] is None
    assert sample["verdict"].startswith("ATTRIBUTION REVIEW")
    # Preserve the unassigned loss once at the whole-account level.
    corpus = build_settled_records(rows, [PAID, PAID])
    outcomes = [r for r in corpus if r.get("outcome")]
    assert len(outcomes) == 1 and outcomes[0]["source"] == "settlement"
    assert outcomes[0]["outcome"]["pnl"] == -1.01


@pytest.mark.parametrize("make", [zero, refused, legacy])
def test_verified_zero_or_refusal_cannot_absorb_a_loss_or_block_another_buy(make):
    extra = make()
    assert unassigned_settlements([extra], [PAID]) == 0
    for rows in ([BUY, extra], [extra, BUY]):
        records, n = reconcile_outcomes(rows, [PAID])
        assert n == 1
        assert records[rows.index(BUY)]["outcome"]["pnl"] == -1.01
        assert records[rows.index(extra)] == extra
        assert unassigned_settlements(records, [PAID]) == 0
        assert not disputed_outcomes(records, [PAID])


@pytest.mark.parametrize(
    "change",
    [
        {"voided": "false"},
        {"voided": 1},
        {"status": "pending"},
        {"status": "rejected"},
        {"order_outcome": "outcome_unknown"},
        {"terminal_receipt": None},
        {"terminal_receipt": {}},
        {"submission_route": "simulation"},
        {"client_order_id": "unknown"},
        {"subaccount_number": 1},
        {"original_count": 10},
        {"requested_price": 0.7},
        {"order_id": "changed"},
        {"market_ticker": "OTHER"},
        {"book_side": "bid"},
        {"outcome_side": "yes"},
    ],
)
def test_inconsistent_void_cannot_hide_beside_a_valid_order(change):
    row = dict(zero(), **change)
    assert unassigned_settlements([row], [PAID]) == 1
    review(row)


@pytest.mark.parametrize(
    "change",
    [
        {"fill_count_fp": "1.25", "taker_fill_cost_dollars": "0.6250"},
        {"status": "resting"},
        {"maker_fees_dollars": "0.01"},
        {"ticker": "OTHER"},
        {"book_side": "bid"},
        {"order_id": "changed"},
        {"client_order_id": "changed"},
    ],
)
def test_zero_marker_must_still_agree_with_final_receipt(change):
    row = zero()
    row["terminal_receipt"].update(change)
    review(row)


@pytest.mark.parametrize(
    "change",
    [
        {"order_id": "fill"},
        {"order_outcome": "outcome_unknown"},
        {"original_count": 5},
        {"terminal_receipt": {}},
        {"requested_price": 0.6},
        {"client_order_id": None},
        {"market_ticker": "OTHER"},
        {"side": "yes", "book_side": "ask"},
    ],
)
def test_rejected_marker_is_checked_before_ignoring_a_request(change):
    review(dict(refused(), **change))


@pytest.mark.parametrize("make", [legacy, refused, zero])
def test_void_and_unrelated_market_cannot_reuse_one_request(make):
    row = make()
    collision = dict(BUY, ticker="OTHER", order_id="mixed", client_order_id=row["client_order_id"])
    before = [BUY, row, collision]
    assert reconcile_outcomes(before, [PAID]) == (before, 0)
    assert unassigned_settlements([row, collision], [PAID]) == 1


def test_void_with_filled_receipt_is_never_ignored():
    filled, change = apply_receipt(request(), order())
    assert change and not filled.get("voided")
    review(dict(filled, voided=True))


def test_void_does_not_block_an_unrelated_position():
    suspect = dict(legacy(), terminal_receipt=None)
    other = dict(BUY, ticker="OTHER", order_id="other-buy", client_order_id="other-request")
    paid = dict(PAID, ticker="OTHER", event="OTHER-EVENT")
    records, n = reconcile_outcomes([BUY, suspect, other], [PAID, paid])
    assert n == 1 and records[2]["outcome"]["pnl"] == -1.01
    assert unassigned_settlements(records, [PAID, paid]) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"book_side": "bid"},
        {"outcome_side": "yes"},
        {"outcome_side": "no", "book_side": "bid"},
        {"market_ticker": "OTHER"},
        {"book_side": True},
        {"outcome_side": []},
    ],
)
def test_exact_cost_and_size_cannot_override_conflicting_market_or_direction(change):
    row = dict(BUY, **change)
    assert reconcile_outcomes([row], [PAID]) == ([row], 0)
    assert unassigned_settlements([row], [PAID]) == 1


def test_contradictory_market_names_block_both_possible_positions():
    other = dict(BUY, ticker="OTHER", order_id="other-buy", client_order_id="other-request")
    other_cash = dict(PAID, ticker="OTHER", event="OTHER-EVENT")
    extra = dict(legacy(), market_ticker="OTHER")
    rows = [BUY, other, extra]
    paid = [PAID, other_cash]
    assert reconcile_outcomes(rows, paid) == (rows, 0)
    assert unassigned_settlements([extra], paid) == 2


def test_consistent_account_and_direction_aliases_still_match():
    row = dict(BUY, market_ticker="CASE", outcome_side="no", book_side="ask")
    records, n = reconcile_outcomes([row], [PAID])
    assert n == 1 and records[0]["outcome"]["won"] is False
    assert unassigned_settlements(records, [PAID]) == 0


@pytest.mark.parametrize("bad", [None, " ", " CASE", "CASE ", "CA SE", [], {}, True])
def test_an_unidentifiable_market_cannot_be_silently_ignored(bad):
    from kalshi_toolbox.utils.records import RecordError

    rows = [BUY, dict(legacy(), ticker=bad)]
    for compare in (reconcile_outcomes, unassigned_settlements):
        with pytest.raises(RecordError, match="journal market"):
            compare(rows, [PAID])


@pytest.mark.parametrize("old", [False, 0, [], {}, "unknown"])
def test_an_invalid_outcome_never_gets_replaced_by_reconciliation(old):
    from kalshi_toolbox.utils.records import RecordError

    before = deepcopy(BUY)
    row = dict(BUY, outcome=old)
    with pytest.raises(RecordError, match="saved journal outcome"):
        reconcile_outcomes([row], [PAID])
    assert row == dict(before, outcome=old)


def test_raw_and_normalized_receipts_count_the_same_disputed_market():
    bad = dict(legacy(), terminal_receipt=None)
    assert unassigned_settlements([bad], [RAW, PAID]) == 1
