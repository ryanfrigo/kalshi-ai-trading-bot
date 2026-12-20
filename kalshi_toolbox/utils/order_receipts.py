"""Check sell acknowledgments without submitting, retrying or changing an order."""

from decimal import Decimal
import re


def _confirmed(records, field: str, expected: Decimal, *, required: bool) -> bool:
    """Check every supplied fixed-point and legacy count. Never round a partial fill up."""
    found = False
    for record in records:
        for key in (field, field + "_fp"):
            if key not in record:
                continue
            value = record[key]
            if type(value) not in (str, float, int) or not re.fullmatch(
                r"[0-9]{1,16}(?:\.[0-9]{1,2})?", str(value)
            ):
                return False
            if Decimal(str(value)) != expected:
                return False
            found = True
    return found or not required


def exit_acknowledgment(reply: object, request: dict) -> str:
    """Return a display label, or raise for an unverifiable acknowledgment.

    A resting limit order may have been accepted without any fills. For an
    immediate-or-cancel exit there is no resting remainder, so require evidence
    of the whole sale. Never retry an ambiguous reply.
    """
    ambiguous = "unexpected response to sell request"
    if not isinstance(reply, dict) or not isinstance(reply.get("order"), dict):
        raise ValueError(ambiguous)
    order = reply["order"]
    records = (reply, order)
    ioc = any(
        row.get("reduce_only_ioc") is True or row.get("time_in_force") == "immediate_or_cancel"
        for row in records
    )
    if ioc:
        ambiguous = "IOC exit not confirmed in full"
    order_id = order.get("order_id")
    if not isinstance(order_id, str) or not order_id.strip() or not order_id.isprintable():
        raise ValueError(ambiguous)
    for row in records:
        if (
            row.get("order_id", order_id) != order_id
            or any(k in row and row[k] != request[k] for k in ("ticker", "client_order_id"))
            or not isinstance(row.get("reduce_only_ioc", False), bool)
            or "error" in row
            or "errors" in row
            or row.get("status") in ("rejected", "failed", "cancelled", "canceled", "expired")
        ):
            raise ValueError(ambiguous)
    if not ioc:
        return "limit sell accepted"
    if not _confirmed(records, "fill_count", Decimal(str(request["count"])), required=True):
        raise ValueError(ambiguous)
    if not _confirmed(records, "remaining_count", Decimal(0), required=False):
        raise ValueError(ambiguous)
    return "IOC sell filled"


def check_resting_page(reply: object) -> dict:
    """Refuse missing, null or malformed pages before generic pagination flattens them."""
    if (
        not isinstance(reply, dict)
        or not isinstance(reply.get("orders"), list)
        or "error" in reply
        or "errors" in reply
    ):
        raise ValueError("unreadable order page")
    cursor = reply.get("cursor", "")
    if not isinstance(cursor, str) or not cursor.isprintable() or any(c.isspace() for c in cursor):
        raise ValueError("unreadable order cursor")
    for order in reply["orders"]:
        name = order.get("ticker") if isinstance(order, dict) else None
        if (
            not isinstance(name, str)
            or not name
            or not name.isprintable()
            or any(c.isspace() for c in name)
        ):
            raise ValueError("unreadable resting order")
    return reply
