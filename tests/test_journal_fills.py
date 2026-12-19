"""Tests for fill reconciliation — journaled decisions must reflect what executed.

Pure-function tests with in-memory fixtures (no network, no live Kalshi, no IO).
The scenario that motivated this: a maker order journaled at placement, then
cancelled unfilled — a phantom prediction that must never earn an outcome or
count toward calibration / the Edge Policy.

Covers:
  - reconcile_fills: save terminal evidence, void on zero fills, shrink on partial
    fill, leave resting / already settled / already voided / legacy
    (no order_id); no in-place mutation; idempotency.
  - reconcile_outcomes: a voided record is skipped even when its market settles.
"""
from kalshi_toolbox.agent.journal import make_decision_record, reconcile_fills
from kalshi_toolbox.agent.learnings import reconcile_outcomes


def _rec(order_id="oid-1", count=70, **kw):
    return make_decision_record(
        ticker=kw.pop("ticker", "KXALIENS-27"),
        side="no",
        count=count,
        price=0.92,
        est_prob=0.98,
        order_id=order_id,
        ts="2026-07-03T05:44:37+00:00",
        **kw,
    )


def _review(records, fills, resting_order_ids, confirmed="0"):
    # An independent terminal order proves finality. Fill rows only corroborate it.
    order = dict(
        order_id="oid-1",
        ticker="KXALIENS-27",
        outcome_side="no",
        status="canceled",
        fill_count_fp=confirmed,
    )
    export = [
        dict(row, ticker="KXALIENS-27", outcome_side="no", fill_id=f"part-{i}")
        for i, row in enumerate(fills)
    ]
    return reconcile_fills(records, export, resting_order_ids, terminal_orders=[order])


def _fill(order_id, count):
    # Mirror the real Kalshi fill shape: count arrives as fixed-point string
    # ``count_fp`` ("45.00"), not an integer ``count``.
    return {"order_id": order_id, "count_fp": f"{count}.00"}


def test_legacy_integer_count_field_also_accepted():
    updated, _ = _review(
        [_rec(count=70)], [{"order_id": "oid-1", "count": 70}], set(), confirmed="70"
    )
    assert "voided" not in updated[0]
    assert "terminal_receipt" in updated[0]


# ---------------------------------------------------------------------------
# reconcile_fills
# ---------------------------------------------------------------------------


def test_zero_fills_and_not_resting_voids_record():
    updated, changes = _review([_rec()], fills=[], resting_order_ids=set(), confirmed="0")
    assert updated[0]["voided"] is True
    assert "cancelled" in updated[0]["voided_reason"]
    assert changes == [{"ticker": "KXALIENS-27", "order_id": "oid-1", "change": "voided (0 fills)"}]


def test_partial_fill_shrinks_count_and_keeps_original():
    updated, changes = _review(
        [_rec(count=70)], fills=[_fill("oid-1", 30)], resting_order_ids=set(), confirmed="30"
    )
    assert updated[0]["count"] == 30
    assert updated[0]["original_count"] == 70
    assert "voided" not in updated[0]
    assert "partial fill" in changes[0]["change"]


def test_partial_fills_sum_across_multiple_fills():
    updated, _ = _review(
        [_rec(count=70)],
        fills=[_fill("oid-1", 30), _fill("oid-1", 40)],
        resting_order_ids=set(),
        confirmed="70",
    )
    assert "voided" not in updated[0]  # 30 + 40 = 70 = fully filled
    assert updated[0]["count"] == 70 and "terminal_receipt" in updated[0]


def test_still_resting_is_untouched():
    rec = _rec()
    updated, changes = _review([rec], fills=[], resting_order_ids={"oid-1"}, confirmed="0")
    assert updated[0] is rec
    assert changes == []


def test_fully_filled_keeps_size():
    rec = _rec(count=70)
    updated, changes = _review(
        [rec], fills=[_fill("oid-1", 70)], resting_order_ids=set(), confirmed="70"
    )
    assert {k: v for k, v in updated[0].items() if k != "terminal_receipt"} == rec
    assert updated[0]["terminal_receipt"]["fill_count_fp"] == str(rec["count"])
    assert len(changes) == 1 and "terminal" in changes[0]["change"]


def test_legacy_record_without_order_id_is_untouched():
    rec = _rec(order_id=None)
    updated, changes = _review([rec], fills=[], resting_order_ids=set(), confirmed="0")
    assert updated[0] is rec
    assert changes == []


def test_settled_record_is_untouched():
    rec = _rec()
    rec["outcome"] = {"won": True, "pnl": 5.6}
    updated, changes = _review([rec], fills=[], resting_order_ids=set(), confirmed="0")
    assert updated[0] is rec
    assert changes == []


def test_idempotent_on_already_voided():
    once, _ = _review([_rec()], fills=[], resting_order_ids=set(), confirmed="0")
    twice, changes = _review(once, fills=[], resting_order_ids=set(), confirmed="0")
    assert twice[0] == once[0]
    assert changes == []


def test_input_records_are_not_mutated():
    rec = _rec()
    _review([rec], fills=[], resting_order_ids=set(), confirmed="0")
    assert "voided" not in rec  # changed record was a copy


# ---------------------------------------------------------------------------
# reconcile_outcomes must skip voided records
# ---------------------------------------------------------------------------


def test_voided_record_never_earns_an_outcome():
    voided, _ = _review([_rec()], fills=[], resting_order_ids=set(), confirmed="0")
    settlement = {
        "ticker": "KXALIENS-27",
        "market_result": "no",
        "yes_count_fp": "0.00",
        "no_count_fp": "1.00",
        "yes_total_cost_dollars": "0.0000",
        "no_total_cost_dollars": "0.7000",
        "fee_cost": "0.0100",
        "revenue": 100,
    }
    reconciled, newly = reconcile_outcomes(voided, [settlement])
    assert newly == 0
    assert reconciled[0].get("outcome") is None


# ---------------------------------------------------------------------------
# Fractional contract counts must survive reconciliation
# ---------------------------------------------------------------------------


def _fill_fp(order_id, count_fp):
    return {"order_id": order_id, "count_fp": count_fp}


def test_fractional_count_fully_filled_keeps_size():
    rec = _rec(count=2.5)
    updated, changes = _review(
        [rec],
        fills=[_fill_fp("oid-1", "1.25"), _fill_fp("oid-1", "1.25")],
        resting_order_ids=set(),
        confirmed="2.5",
    )
    assert {k: v for k, v in updated[0].items() if k != "terminal_receipt"} == rec
    assert updated[0]["terminal_receipt"]["fill_count_fp"] == str(rec["count"])
    assert len(changes) == 1 and "terminal" in changes[0]["change"]


def test_fractional_fills_that_sum_to_count_do_not_shrink():
    rec = _rec(count=2.5)
    updated, changes = _review(
        [rec],
        fills=[_fill_fp("oid-1", "0.75"), _fill_fp("oid-1", "1.75")],
        resting_order_ids=set(),
        confirmed="2.5",
    )
    assert {k: v for k, v in updated[0].items() if k != "terminal_receipt"} == rec
    assert updated[0]["terminal_receipt"]["fill_count_fp"] == str(rec["count"])
    assert len(changes) == 1 and "terminal" in changes[0]["change"]


def test_fractional_partial_fill_keeps_fractional_count():
    updated, _ = _review(
        [_rec(count=2.5)],
        fills=[_fill_fp("oid-1", "1.5")],
        resting_order_ids=set(),
        confirmed="1.5",
    )
    assert updated[0]["count"] == 1.5
    assert updated[0]["original_count"] == 2.5


def test_integral_fractional_fill_stays_int():
    updated, _ = _review(
        [_rec(count=3)],
        fills=[_fill_fp("oid-1", "1.00"), _fill_fp("oid-1", "1.00")],
        resting_order_ids=set(),
        confirmed="2",
    )
    assert updated[0]["count"] == 2
    assert isinstance(updated[0]["count"], int)
    assert updated[0]["original_count"] == 3


def test_legacy_integer_fill_shrinks_count():
    updated, _ = _review(
        [_rec(count=3)],
        fills=[{"order_id": "oid-1", "count": 2}],
        resting_order_ids=set(),
        confirmed="2",
    )
    assert updated[0]["count"] == 2


# ---------------------------------------------------------------------------
# make_decision_record keeps fractional counts
# ---------------------------------------------------------------------------


def test_make_decision_record_keeps_fractional_count():
    assert _rec(count=2.5)["count"] == 2.5


def test_make_decision_record_integral_count_stays_int():
    count = _rec(count=3.0)["count"]
    assert count == 3
    assert isinstance(count, int)


def test_many_hundredth_fills_sum_to_count_do_not_shrink():
    # 250 x "0.01" accumulates float drift; a fully filled order must not look partial.
    rec = _rec(count=2.5)
    updated, changes = _review(
        [rec],
        fills=[_fill_fp("oid-1", "0.01") for _ in range(250)],
        resting_order_ids=set(),
        confirmed="2.5",
    )
    assert {k: v for k, v in updated[0].items() if k != "terminal_receipt"} == rec
    assert updated[0]["terminal_receipt"]["fill_count_fp"] == str(rec["count"])
    assert len(changes) == 1 and "terminal" in changes[0]["change"]
