"""A stale saved prediction cannot replace confirmed account cash."""

from copy import deepcopy

import pytest

from kalshi_toolbox.agent.learnings import calibration_table, reconcile_outcomes
from kalshi_toolbox.agent.policy import build_settled_records, merge_settlement_records
from kalshi_toolbox.agent.settle import settlement_pnl
from tests.test_shared_settlements import BUY, RAW, SETTLED


def _journal():
    rows, count = reconcile_outcomes([dict(BUY, method="example")], [SETTLED])
    assert count == 1
    return rows


def _account_only(rows, cash):
    settled = [r for r in rows if r.get("outcome")]
    assert len(settled) == 1
    assert settled[0].get("source") == "settlement"
    assert settled[0]["outcome"]["pnl"] == cash["pnl"]
    assert settled[0]["est_prob"] is None and not settled[0].get("method")
    assert not calibration_table(rows)


@pytest.mark.parametrize(
    "change",
    ["loss", "fees", "resolution", "quantity", "mixed", "pending", "source", "won", "zero"],
)
@pytest.mark.parametrize("merge", [build_settled_records, merge_settlement_records])
def test_disputed_market_keeps_cash_once_and_drops_the_forecast(change, merge):
    rows = _journal()
    cash = SETTLED
    if change == "loss":
        cash = settlement_pnl(dict(RAW, market_result="no", revenue_dollars="0"))
    elif change == "fees":
        cash = settlement_pnl(dict(RAW, fee_cost="0.06"))
    elif change == "resolution":
        rows[0]["outcome"]["settled_time"] = "2020-01-01T00:00:00Z"
    elif change == "quantity":
        cash = settlement_pnl(
            dict(RAW, yes_count_fp="3.50", yes_total_cost_dollars="1.125", revenue_dollars="3.50")
        )
    elif change == "mixed":
        rows.append(dict(BUY, order_id="other", count=1, side="no"))
    elif change == "pending":
        rows[0]["status"] = "pending"
    elif change == "source":
        rows[0]["outcome"]["pnl_source"] = "other"
    elif change == "won":
        rows[0]["outcome"]["won"] = 1
    elif change == "zero":
        rows[0]["voided"] = True
    before = deepcopy((rows, cash))
    _account_only(merge(rows, [cash, cash]), cash)
    assert before == (rows, cash)


def test_one_forged_share_suppresses_all_forecasts_for_that_market_only():
    a = dict(BUY, count=1.25, order_id="one")
    b = dict(BUY, count=1.25, order_id="two")
    c = dict(BUY, ticker="OTHER", order_id="three")
    other = dict(SETTLED, ticker="OTHER")
    rows, count = reconcile_outcomes([a, b, c], [SETTLED, other])
    assert count == 3
    rows[1]["outcome"]["pnl"] += 1
    before = deepcopy(rows)
    corpus = merge_settlement_records(rows, [SETTLED, other])
    _account_only([row for row in corpus if row["ticker"] == BUY["ticker"]], SETTLED)
    assert [r for r in corpus if r["ticker"] == "OTHER"] == [before[2]]
    assert rows == before


def test_saved_allocation_without_the_underlying_settlement_is_not_counted():
    rows = _journal()
    before = deepcopy(rows)
    corpus = build_settled_records(rows, [])
    assert not any(r.get("outcome") for r in corpus)
    assert rows == before


def test_undisputed_label_does_not_add_the_whole_position_twice():
    original = _journal()
    assert merge_settlement_records(original, [SETTLED, SETTLED]) == original


def test_legacy_result_without_a_settlement_is_also_withheld():
    old = dict(BUY, outcome={"won": True, "pnl": 10.0})
    summary = build_settled_records([old], [])
    assert not [row for row in summary if row.get("outcome")]
    assert old["outcome"]["pnl"] == 10


def test_every_fictional_prediction_in_the_demo_is_rebuilt_from_cash():
    from kalshi_toolbox.agent.journal import load_journal
    from kalshi_toolbox.agent.settle import load_settlements
    from kalshi_toolbox.agent.outcome_review import disputed_outcomes

    journal = load_journal("kalshi_toolbox/data/fixtures/demo_journal.jsonl", strict=True)
    cash = load_settlements("kalshi_toolbox/data/fixtures/demo_settlements.jsonl", strict=True)
    assert len(journal) == 6 and all(row["outcome"] is None for row in journal)
    labels, added = reconcile_outcomes(journal, cash)
    assert added == 6 and not disputed_outcomes(labels, cash)
    assert len(build_settled_records(journal, cash)) == len(cash)
    assert all(row["outcome"]["settled_time"] > row["ts"] for row in labels)
