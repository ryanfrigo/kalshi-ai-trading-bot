"""One exchange reply cannot contradict a saved V2 request. No transport."""

import itertools

import pytest

from kalshi_toolbox.agent.toolbelt import _acknowledged_order
from kalshi_toolbox.clients.kalshi_client import build_order_v2_payload
from kalshi_toolbox.utils.direct_receipts import verify_acknowledgement


def terms(side="yes", action="buy", kind="limit"):
    return {
        "ticker": "FICTION",
        "client_order_id": "attempt",
        "side": side,
        "action": action,
        "type_": kind,
        "count": 5,
        side + "_price": 64,
    }


def reply(**changes):
    return {
        "order_id": "order",
        "client_order_id": "attempt",
        "fill_count": "1.25",
        "remaining_count": "3.75",
        "average_fill_price": "0.6300",
        "average_fee_paid": "0.0123",
        **changes,
    }


def both_refuse(raw, intent=None):
    intent = intent or terms()
    with pytest.raises(ValueError):
        verify_acknowledgement(raw, build_order_v2_payload(**intent))
    with pytest.raises(ValueError):
        _acknowledged_order(raw, intent)


@pytest.mark.parametrize(
    "change",
    [
        {"side": "ask"},
        {"side": "yes"},
        {"side": "bad"},
        {"action": "sell", "side": "yes"},
        {"action": "sell"},
        {"count": "4"},
        {"initial_count_fp": "6.00"},
        {"initial_count": "4.00"},
        {"fill_count_fp": "0.75"},
        {"remaining_count_fp": "3.00"},
        {"fill_count_fp": 1.25},
        {"fill_count": True},
        {"fill_count": 1.25},
        {"fill_count": "1.251"},
        {"fill_count": "0.00"},
        {"remaining_count": "4.00"},
        {"remaining_count": "-1"},
        {"type": "market"},
        {"time_in_force": "immediate_or_cancel"},
        {"expiration_time": 1234},
        {"post_only": 1},
        {"reduce_only": True},
        {"self_trade_prevention_type": "maker"},
        {"outcome_side": "no"},
        {"book_side": "ask"},
        {"book_side": None},
        {"status": "executed"},
        {"status": None},
        {"status": "rejected"},
        {"price": "0.6500"},
        {"yes_price_dollars": "0.6500"},
        {"no_price_dollars": "0.3500"},
        {"yes_price": 65},
        {"no_price": "36"},
        {"no_price": True},
        {"average_fill_price": "0.640001"},
        {"average_fill_price": "NaN"},
        {"average_fill_price": None},
        {"average_fee_paid": -1},
        {"average_fee_paid": "-0.01"},
        {"error": {"code": "rejected"}},
        {"recovered_by_client_order_id": True},
    ],
)
def test_conflicting_term_is_never_accepted(change):
    both_refuse(reply(**change))


@pytest.mark.parametrize(
    "change",
    [
        {"fill_count": "1.24"},
        {"remaining_count_fp": "0"},
        {"average_fee_paid": "0.012"},
        {"average_fill_price": "0.62"},
        {"side": "ask"},
        {"status": "executed"},
        {"error": {}},
        {"price": "0.65"},
        {"exchange_index": 1},
        {"subaccount": True},
    ],
)
def test_nested_reply_cannot_hide_conflicting_fields(change):
    both_refuse({"order": reply(), **change})


@pytest.mark.parametrize("side,action", tuple(itertools.product(("yes", "no"), ("buy", "sell"))))
def test_direction_and_improvement_are_measured_on_yes_book(side, action):
    intent = terms(side, action)
    wire = build_order_v2_payload(**intent)
    bid = wire["side"] == "bid"
    improved = {
        ("yes", "buy"): "0.63",
        ("yes", "sell"): "0.65",
        ("no", "buy"): "0.37",
        ("no", "sell"): "0.35",
    }[side, action]
    row = reply(
        **wire,
        book_side=wire["side"],
        outcome_side="yes" if bid else "no",
        average_fill_price=improved,
        fill_count_fp="1.25",
        status="resting",
        yes_price=64 if side == "yes" else 36,
        no_price=36 if side == "yes" else 64,
    )
    verify_acknowledgement(row, wire)
    assert _acknowledged_order({"order": row, **row}, intent) == ("order", 1.25)
    both_refuse(dict(row, average_fill_price="0.99" if bid else "0.01"), intent)
    both_refuse(dict(row, side="ask" if bid else "bid"), intent)


@pytest.mark.parametrize(
    "change",
    [
        {"status": "resting"},
        {"remaining_count": "1"},
        {"average_fee_paid": "0.00"},
        {"average_fill_price": "0.50"},
        {"status": "executed"},
        {"time_in_force": "good_till_canceled"},
    ],
)
def test_ioc_zero_cannot_be_resting_or_have_execution_terms(change):
    intent = terms(kind="market")
    base = dict(order_id="order", fill_count="0", remaining_count="0")
    assert _acknowledged_order(base, intent) == ("order", 0)
    both_refuse(dict(base, **change), intent)


def test_an_id_only_identifies_an_order_it_does_not_establish_any_fill():
    assert _acknowledged_order({"order_id": "order"}, terms()) == ("order", None)
    both_refuse({"order_id": "order", "average_fill_price": "0.60"})
    both_refuse({"order_id": "order", "average_fee_paid": "0.0100"})
    both_refuse(
        {"order_id": "order", "fill_count": "5", "remaining_count": "0", "status": "resting"}
    )


def test_large_fill_cannot_round_up_to_a_complete_close():
    request = dict(terms("yes", "sell"), reduce_only=True, count=10**16)
    row = dict(order_id="sale", reduce_only_ioc=True, fill_count="9999999999999999.99")
    with pytest.raises(ValueError):
        _acknowledged_order(row, request)
    row["fill_count"] = "9999999999999999.00"
    assert _acknowledged_order(row, request) == ("sale", 10**16 - 1)
    both_refuse(
        {"order_id": "order", "fill_count": "3", "remaining_count": "0", "status": "executed"}
    )


@pytest.mark.parametrize("state", ["canceled", "expired"])
def test_immediate_partial_and_absent_fee_are_valid(state):
    row = reply(status=state, remaining_count="0")
    del row["average_fee_paid"]
    assert _acknowledged_order(row, terms(kind="market")) == ("order", 1.25)
