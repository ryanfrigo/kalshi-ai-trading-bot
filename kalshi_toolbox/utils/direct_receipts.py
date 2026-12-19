"""Check an immediate order reply against the exact V2 wire request.

An ID can link an order without proving execution. GET evidence, including
recovered replies, follows the separate order-history reconciliation path.
https://docs.kalshi.com/api-reference/orders/create-order-v2
"""

from dataclasses import dataclass
from decimal import Decimal

from kalshi_toolbox.utils.balances import exact_amounts, fixed_amount, fixed_count
from kalshi_toolbox.utils.order_evidence import (
    TERMINAL,
    direction,
    identifier,
    require_primary,
    requested_direction,
)


@dataclass(frozen=True)
class Acknowledgement:
    order_id: str
    filled: Decimal | None
    remaining: Decimal | None
    yes_average: Decimal | None
    average_fee: Decimal | None


def reported_count(row: dict, name: str) -> Decimal | None:
    """A legacy integer may corroborate a fixed-point string. Never choose between them."""
    values = set()
    for field in (name, name + "_fp"):
        if field in row:
            value = row[field]
            if field == name and type(value) is int:
                value = str(value)
            values.add(fixed_count(value))
    if len(values) > 1:
        raise ValueError("conflicting quantities")
    return next(iter(values), None)


def _terms(row: dict, sent: dict, oid: str, count: Decimal, price: Decimal) -> None:
    require_primary(row)
    if row.get("error") is not None or "recovered_by_client_order_id" in row:
        raise ValueError("expected a direct response")
    if "reduce_only_ioc" in row and (
        row["reduce_only_ioc"] is not True or sent.get("reduce_only") is not True
    ):
        raise ValueError("unexpected IOC flag")
    for key, expected in (
        ("order_id", oid),
        ("client_order_id", sent["client_order_id"]),
        ("ticker", sent["ticker"]),
        ("market_ticker", sent["ticker"]),
        ("time_in_force", sent["time_in_force"]),
        ("type", "limit"),
        ("expiration_time", sent.get("expiration_time")),
        ("self_trade_prevention_type", sent.get("self_trade_prevention_type", "taker_at_cross")),
    ):
        if key in row and (type(row[key]) is not type(expected) or row[key] != expected):
            raise ValueError("conflicting order acknowledgement")
    for key in ("reduce_only", "post_only", "cancel_order_on_pause"):
        if key in row and row[key] is not sent.get(key, False):
            raise ValueError("changed order condition")
    if "ts_ms" in row and (type(row["ts_ms"]) is not int or row["ts_ms"] <= 0):
        raise ValueError("invalid receipt timestamp")

    intent = "yes" if sent["side"] == "bid" else "no"
    if "outcome_side" in row or "book_side" in row:
        if direction(row) != intent:
            raise ValueError("changed exposure")
    if row.get("side") in ("bid", "ask"):
        if row["side"] != sent["side"] or "action" in row:
            raise ValueError("changed book side")
    elif "side" in row or "action" in row:
        if requested_direction(row) != intent:
            raise ValueError("changed direction")

    for name in ("count", "initial_count"):
        value = reported_count(row, name)
        if value is not None and value != count:
            raise ValueError("changed quantity")
    for key, wanted in (
        ("price", price),
        ("yes_price_dollars", price),
        ("no_price_dollars", 1 - price),
    ):
        if key in row and fixed_amount(row[key]) != wanted:
            raise ValueError("changed book price")
    for key, wanted in (("yes_price", price), ("no_price", 1 - price)):
        if key in row and (type(row[key]) is not int or row[key] != wanted * 100):
            raise ValueError("conflicting price units")


@exact_amounts()
def verify_acknowledgement(data: object, submitted: dict) -> Acknowledgement:
    """Reject contradictory fields even when they are duplicated outside 'order'."""
    if not isinstance(data, dict) or not isinstance(order := data.get("order", data), dict):
        raise ValueError("missing order acknowledgement")
    oid = identifier(order.get("order_id"))
    identifier(submitted["client_order_id"])
    identifier(submitted["ticker"])
    count = fixed_count(submitted["count"])
    price = fixed_amount(submitted["price"])
    if (
        oid.startswith("coid:")
        or not count
        or not 0 < price < 1
        or submitted["side"] not in ("bid", "ask")
        or submitted["time_in_force"] not in ("good_till_canceled", "immediate_or_cancel")
    ):
        raise ValueError("invalid order terms")
    _terms(order, submitted, oid, count, price)
    filled = reported_count(order, "fill_count")
    remaining = reported_count(order, "remaining_count")
    if order is not data:
        _terms(data, submitted, oid, count, price)
        for name, expected in (("fill_count", filled), ("remaining_count", remaining)):
            outer = reported_count(data, name)
            if outer is not None and outer != expected:
                raise ValueError("conflicting response counts")
        for field in ("status", "average_fill_price", "average_fee_paid", "ts_ms"):
            if field in data and data[field] != order.get(field):
                raise ValueError("conflicting execution fields")

    ioc = submitted["time_in_force"] == "immediate_or_cancel"
    if (filled or 0) + (remaining or 0) > count or (ioc and remaining):
        raise ValueError("excess quantity")
    if "status" in order:
        status = order["status"]
        if status == "resting":
            if ioc or not remaining or filled is None or filled + remaining != count:
                raise ValueError("inconsistent resting count")
        elif status not in TERMINAL or remaining or (status == "executed" and filled != count):
            raise ValueError("unverified terminal status")

    average = fee = None
    if "average_fill_price" in order:
        average = fixed_amount(order["average_fill_price"])
        if (
            not filled
            or not 0 < average < 1
            or (average > price if submitted["side"] == "bid" else average < price)
        ):
            raise ValueError("fill outside limit")
    if "average_fee_paid" in order:
        fee = fixed_amount(order["average_fee_paid"])
        if not filled:
            raise ValueError("fee without execution")
    return Acknowledgement(oid, filled, remaining, average, fee)
