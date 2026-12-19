"""Apply an identified terminal order to one decision. No lookups or persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction

from kalshi_toolbox.utils.balances import exact_amounts, fixed_amount, fixed_count
from kalshi_toolbox.utils.order_evidence import (
    identifier,
    requested_direction,
    require_primary,
    side_limit,
    terminal_snapshot,
    verify_identity,
    verify_quantity,
    verify_submission,
)


def _position_size(raw: Decimal) -> int | float:
    count = int(raw) if raw == int(raw) else float(raw)
    if Decimal(str(count)) != raw:
        raise ValueError("Quantity cannot be recorded without rounding")
    return count


def _check_terms(rec: dict, order: dict, maximum: Decimal, intended: Decimal) -> None:
    """Match a saved guarded request, allowing price improvement only on execution."""
    tif = {"limit": "good_till_canceled", "market": "immediate_or_cancel"}[rec["order_type"]]
    reduced = rec.get("reduce_only_ioc", False)
    if type(reduced) is not bool:
        raise ValueError("Invalid reduction flag")
    if reduced:
        if rec["action"] != "sell" or "expiration_ts" in rec:
            raise ValueError("Unexpected reduced order")
        tif = "immediate_or_cancel"
    if order.get("type", "limit") != "limit" or intended * 100 != int(intended * 100):
        raise ValueError("Unexpected limit order")
    verify_submission(
        order,
        {
            "client_order_id": rec["client_order_id"],
            "ticker": rec["ticker"],
            "side": "bid" if requested_direction(rec) == "yes" else "ask",
            "count": format(maximum, "f"),
            "price": format(intended if rec["side"] == "yes" else 1 - intended, "f"),
            "time_in_force": tif,
            "reduce_only": reduced,
        },
    )
    if "expiration_ts" in rec and tif == "good_till_canceled":
        stamp = rec["expiration_ts"]
        if type(stamp) is not int or stamp <= 0:
            raise ValueError("Invalid expiration")
        value = order["expiration_time"]
        if type(value) is int and value == stamp:
            return
        if not isinstance(value, str):
            raise ValueError("Unverified expiration")
        at = datetime.fromisoformat(value)
        if at.tzinfo is None or at != datetime.fromtimestamp(stamp, timezone.utc):
            raise ValueError("Changed expiration")
    elif order.get("expiration_time") is not None:
        raise ValueError("Unrequested expiration")


def _price(
    rec: dict, order: dict, filled: Decimal, maximum: Decimal, pending: bool
) -> Decimal | Fraction | None:
    typed = "order_type" in rec
    costs = ("taker_fill_cost_dollars", "maker_fill_cost_dollars")
    average = order.get("average_fill_price")
    if not filled and average is not None:
        raise ValueError("Price without execution")
    detailed = pending or typed or average is not None or any(k in order for k in costs)
    if not detailed and not any(k in order for k in ("yes_price_dollars", "no_price_dollars")):
        return None  # Legacy quantity-only evidence. Do not invent execution prices.

    limit = side_limit(order, rec["side"])
    intended = fixed_amount(str(rec.get("requested_price", rec["price"])))
    if not 0 < intended < 1:
        raise ValueError("Invalid request price")
    buy = rec["action"] == "buy"
    if typed:
        _check_terms(rec, order, maximum, intended)
    elif "terminal_receipt" not in rec and (limit > intended if buy else limit < intended):
        raise ValueError("Execution outside original limit")
    if not detailed:
        return None

    cost = sum(fixed_amount(order[field]) for field in costs)
    if not filled:
        return None
    actual = None
    if average is not None:
        yes = fixed_amount(average)
        actual = yes if rec["side"] == "yes" else 1 - yes
    if buy:
        # Execution costs on the purchased leg exclude fees. Check any second
        # representation against the same cash amount, never against a limit.
        if actual is not None and actual * filled != cost:
            raise ValueError("Conflicting purchase evidence")
        # The average may repeat indefinitely. Compare the exact ratio to
        # the limit before converting to the journal's display type.
        actual = Fraction(cost) / Fraction(filled)
    # A buy-side cost cannot establish a sale's proceeds.
    if actual is None or not 0 < actual < 1 or (actual > limit if buy else actual < limit):
        raise ValueError("Unverified execution price")
    return actual


@exact_amounts()
def apply_terminal(rec: dict, order: dict, *, pending: bool) -> tuple[dict, Decimal]:
    """Caller has established unique claims. Check identity, terms and any earlier snapshot."""
    require_primary(rec)
    oid = verify_identity(order, rec["ticker"], rec["side"], rec["action"])
    if rec.get("order_id") != oid and not (pending and rec.get("order_id") is None):
        raise ValueError("Wrong order")
    if pending or "client_order_id" in rec:
        if identifier(rec["client_order_id"]) != order.get("client_order_id"):
            raise ValueError("Wrong request")
    current = fixed_count(str(rec["count"]))
    maximum = fixed_count(str(rec.get("original_count", rec["count"])))
    filled = verify_quantity(order, maximum)
    if current <= 0 or ("original_count" in rec and filled != current):
        raise ValueError("Prior quantity conflicts with order")
    snapshot: dict = terminal_snapshot(order)
    if "order_type" in rec:
        # Prices and counts alone could be transplanted to a different order.
        # Bind a new receipt to the checked IDs and the original request type.
        snapshot.update(
            order_id=oid,
            client_order_id=order["client_order_id"],
            ticker=order["ticker"],
            book_side="bid" if requested_direction(rec) == "yes" else "ask",
            requested_order_type=rec["order_type"],
        )
        for key in ("type", "time_in_force", "reduce_only"):
            if key in order:
                snapshot[key] = order[key]
        if order.get("expiration_time") is not None:
            snapshot["expiration_time"] = rec.get("expiration_ts")
    if pending and ("terminal_receipt" in rec or "original_count" in rec):
        raise ValueError("Inconsistent pending record")
    price = _price(rec, order, filled, maximum, pending)
    if "terminal_receipt" in rec:
        if snapshot != rec["terminal_receipt"] or current != filled:
            raise ValueError("Previous terminal evidence changed")
        if price is not None and float(price) != rec["price"]:
            raise ValueError("Saved execution price changed")
        return rec, filled
    updated = dict(rec, order_id=oid, terminal_receipt=snapshot)
    if pending:
        updated.pop("status", None)
        updated.pop("order_outcome", None)
    if not filled:
        reason = "cancelled" if order["status"] == "canceled" else order["status"]
        updated.update(voided=True, voided_reason=f"order {reason} with zero fills")
    else:
        if price is not None:
            updated.update(requested_price=rec["price"], price=float(price))
        if filled != current:
            updated.update(count=_position_size(filled), original_count=_position_size(maximum))
    return updated, filled


def verify_saved_terms(rec: dict) -> Fraction | None:
    """Require a terminal receipt for a guarded order before attributing a result.

    Older journals lack order_type and retain the legacy quantity/cost test.
    Return the original execution cost for guarded purchases. Rechecking
    a stored copy can detect inconsistencies but cannot prove authorship.
    """
    receipt = rec.get("terminal_receipt")
    if "order_type" not in rec:
        if isinstance(receipt, dict) and "requested_order_type" in receipt:
            raise ValueError("Guarded request type missing")
        return
    if not isinstance(receipt, dict) or not receipt or "requested_price" not in rec:
        raise ValueError("Guarded order has no verified execution")
    _, filled = apply_terminal(rec, receipt, pending=False)
    if not filled:
        raise ValueError("Guarded order did not fill")
    if rec["action"] == "buy":
        return Fraction(fixed_amount(receipt["taker_fill_cost_dollars"])) + Fraction(
            fixed_amount(receipt["maker_fill_cost_dollars"])
        )
    return None
