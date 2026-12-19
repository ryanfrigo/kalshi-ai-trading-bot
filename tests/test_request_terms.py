"""A matching request ID cannot override an amended order or ambiguous proceeds."""
from datetime import datetime, timezone

import pytest

from kalshi_toolbox.agent.fill_review import review_orders
from kalshi_toolbox.agent.pending import apply_receipt


def request(**overrides):
    return dict(
        dict(
            ticker="CASE",
            client_order_id="request",
            order_id=None,
            side="no",
            action="buy",
            price=0.60,
            count=5,
            order_type="limit",
            expiration_ts=2_000_000_000,
            status="pending",
            order_outcome="outcome_unknown",
            submission_route="cli",
        ),
        **overrides,
    )


def order(**overrides):
    return dict(
        dict(
            ticker="CASE",
            client_order_id="request",
            order_id="order",
            status="canceled",
            book_side="ask",
            no_price_dollars="0.6000",
            yes_price_dollars="0.4000",
            initial_count_fp="5.00",
            remaining_count_fp="0.00",
            fill_count_fp="1.25",
            taker_fill_cost_dollars="0.6250",
            maker_fill_cost_dollars="0.00",
            expiration_time=datetime.fromtimestamp(2_000_000_000, timezone.utc).isoformat(),
        ),
        **overrides,
    )


def acknowledged(rec):
    return dict(
        {k: v for k, v in rec.items() if k not in ("status", "order_outcome")}, order_id="order"
    )


def both_must_hold(rec, response):
    assert apply_receipt(rec, response) == (rec, "")
    row = acknowledged(rec)
    rows, changes, skipped = review_orders([row], None, set(), [response])
    assert rows == [row] and changes == [] and len(skipped) == 1


@pytest.mark.parametrize(
    "changes",
    [
        dict(no_price_dollars="0.59", yes_price_dollars="0.41"),
        dict(no_price_dollars="0.61", yes_price_dollars="0.39"),
        dict(initial_count_fp="4.0"),
        dict(remaining_count_fp="0.01"),
        dict(status="executed"),
        dict(time_in_force="immediate_or_cancel"),
        dict(reduce_only=True),
        dict(expiration_time="2033-05-18T03:33:19Z"),
        dict(expiration_time="2033-05-18T03:33:20"),
        dict(expiration_time=False),
        dict(average_fill_price="0.4100"),
        dict(taker_fill_cost_dollars="0.89"),
        dict(taker_fill_cost_dollars="0"),
        dict(maker_fees_dollars="nan"),
        dict(type="market"),
    ],
)
def test_either_lookup_path_rejects_changed_terms(changes):
    both_must_hold(request(), order(**changes))


@pytest.mark.parametrize(
    "key",
    [
        "client_order_id",
        "initial_count_fp",
        "remaining_count_fp",
        "no_price_dollars",
        "yes_price_dollars",
        "taker_fill_cost_dollars",
        "maker_fill_cost_dollars",
        "expiration_time",
    ],
)
def test_required_proof_for_a_typed_intent(key):
    r = order()
    del r[key]
    both_must_hold(request(), r)


def test_same_terminal_evidence_for_pending_and_acknowledged_requests():
    rec = request()
    received = order(average_fill_price="0.5000", time_in_force="good_till_canceled", type="limit")
    partial, change = apply_receipt(rec, received)
    assert change and partial["price"] == 0.5 and partial["requested_price"] == 0.6
    assert partial["count"] == 1.25 and partial["original_count"] == 5
    updated, changes, skipped = review_orders([acknowledged(rec)], None, set(), [received])
    assert updated == [partial] and changes and not skipped
    assert review_orders(updated, None, set(), [received]) == (updated, [], [])
    altered = order(expiration_time=2_000_000_001)
    assert review_orders(updated, None, set(), [altered])[2]


def test_saved_verified_price_cannot_be_edited_on_replay():
    partial, _ = apply_receipt(request(), order())
    changed = dict(partial, price=0.49)
    rows, changes, skipped = review_orders([changed], None, set(), [order()])
    assert rows == [changed] and not changes and skipped


def test_market_style_uses_ioc_and_does_not_accept_resting_terms():
    rec = request(order_type="market")
    rec.pop("expiration_ts")
    exchange = order()
    exchange.pop("expiration_time")
    both_must_hold(rec, dict(exchange, time_in_force="good_till_canceled"))
    partial, _ = apply_receipt(rec, dict(exchange, time_in_force="immediate_or_cancel"))
    assert partial["price"] == 0.5 and partial["requested_price"] == 0.6


def test_no_leg_sell_uses_yes_execution_price_not_a_buy_cost():
    rec = request(action="sell")
    received = order(book_side="bid", taker_fill_cost_dollars="0")
    both_must_hold(rec, received)
    both_must_hold(rec, dict(received, average_fill_price="0.4200"))
    partial, change = apply_receipt(rec, dict(received, average_fill_price="0.3100"))
    assert change and partial["price"] == 0.69 and partial["requested_price"] == 0.60


def test_zero_quantity_cannot_record_an_execution_price():
    response = order(fill_count_fp="0", taker_fill_cost_dollars="0", average_fill_price="0.50")
    both_must_hold(request(), response)


def test_legacy_quantity_only_record_remains_reviewable_without_manufacturing_a_price():
    row = acknowledged(request())
    for k in ("order_type", "expiration_ts", "client_order_id"):
        del row[k]
    minimal = dict(
        ticker="CASE", order_id="order", status="canceled", book_side="ask", fill_count_fp="1.25"
    )
    result, changes, skipped = review_orders([row], None, set(), [minimal])
    assert changes and not skipped and result[0]["count"] == 1.25
    assert "requested_price" not in result[0] and result[0]["price"] == row["price"]


def settlement(size=1.25, price=0.50):
    return {
        "ticker": "CASE",
        "event": "CASE",
        "held_side": "no",
        "count": size,
        "won": True,
        "result": "no",
        "cost": size * price,
        "revenue": size,
        "fee": 0,
        "pnl": size * (1 - price),
        "settled_time": "2033-05-19T00:00:00Z",
    }


def test_plain_ack_cannot_earn_a_guarded_outcome_or_calibration():
    from kalshi_toolbox.agent.learnings import reconcile_outcomes, unassigned_settlements
    from kalshi_toolbox.agent.policy import build_settled_records

    rows = [acknowledged(request())]
    outcome = settlement(5, 0.60)
    assert reconcile_outcomes(rows, [outcome]) == (rows, 0)
    assert unassigned_settlements(rows, [outcome]) == 1
    actual = [r for r in build_settled_records(rows, [outcome]) if r.get("outcome")]
    assert len(actual) == 1 and actual[0].get("source") == "settlement"


def test_completed_request_can_match_only_its_recorded_price_and_identity():
    from kalshi_toolbox.agent.learnings import reconcile_outcomes

    result, _ = apply_receipt(request(), order())
    out, n = reconcile_outcomes([result], [settlement()])
    assert n == 1 and out[0]["outcome"]["pnl"] == 0.625
    for change in (
        {"order_id": "other"},
        {"client_order_id": "other"},
        {"order_type": "market"},
        {"requested_price": 0.5},
        {"expiration_ts": 123},
        {"exchange_index": 4},
        {"terminal_receipt": {}},
        {"subaccount_number": True},
    ):
        rows = [dict(result, **change)]
        assert reconcile_outcomes(rows, [settlement()]) == (rows, 0)
    for change in (
        {"fill_count_fp": "5"},
        {"taker_fill_cost_dollars": "0.7500"},
        {"initial_count_fp": "4"},
        {"book_side": "bid"},
        {"status": "resting"},
    ):
        rows = [dict(result, terminal_receipt=dict(result["terminal_receipt"], **change))]
        assert reconcile_outcomes(rows, [settlement()]) == (rows, 0)


def test_duplicate_client_request_in_another_market_blocks_the_claim():
    from kalshi_toolbox.agent.learnings import reconcile_outcomes
    from kalshi_toolbox.agent.attribution import review_sources

    result, _ = apply_receipt(request(), order())
    other = dict(result, order_id="other", ticker="OTHER")
    rows = [result, other]
    assert reconcile_outcomes(rows, [settlement()]) == (rows, 0)
    fill = dict(fill_id="a", ticker="CASE", order_id="order", book_side="ask", count_fp="1.25")
    assert review_sources([fill], rows, [])["observed"] == ["conflict"]
    assert review_sources([fill], [result], [])["observed"] == ["journal_linked"]


def test_governor_can_only_tighten_a_sell_to_reduce_only_ioc():
    rec = request(action="sell", reduce_only_ioc=True)
    rec.pop("expiration_ts")
    exchange = order(
        book_side="bid",
        taker_fill_cost_dollars="0",
        average_fill_price="0.3100",
        time_in_force="immediate_or_cancel",
        reduce_only=True,
    )
    exchange.pop("expiration_time")
    both_must_hold(rec, dict(exchange, time_in_force="good_till_canceled"))
    both_must_hold(rec, dict(exchange, reduce_only=False))
    both_must_hold(dict(rec, reduce_only_ioc=1), exchange)
    both_must_hold(dict(rec, action="buy"), dict(exchange, book_side="ask"))
    partial, change = apply_receipt(rec, exchange)
    assert change and partial["price"] == 0.69 and partial["reduce_only_ioc"] is True
