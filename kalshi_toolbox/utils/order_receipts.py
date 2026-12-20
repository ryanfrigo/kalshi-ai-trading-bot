"""Check sell acknowledgments without submitting, retrying or changing an order."""

from decimal import Context, Decimal, localcontext
import re

from kalshi_toolbox.utils.account_pages import clean_response, hundredths
from kalshi_toolbox.utils.order_lookup import order_outcome, valid_order_id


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


def sale_quantities(reply: dict, request: dict, *, at_most: bool = False) -> tuple[int, int]:
    """Confirm both count fields of a direct automatic sale in integer hundredths."""
    if not clean_response(reply) or not clean_response(reply.get("order")):
        raise ValueError("Missing sale response")
    order = reply["order"]
    oid = order.get("order_id")
    if not valid_order_id(oid) or order.get("client_order_id") != request["client_order_id"]:
        raise ValueError("Unmatched sale")
    for row in (reply, order):
        if (
            row.get("order_id", oid) != oid
            or row.get("ticker", request["ticker"]) != request["ticker"]
            or row.get("client_order_id", request["client_order_id"]) != request["client_order_id"]
            or "recovered_by_client_order_id" in row
            or type(row.get("reduce_only_ioc", False)) is not bool
            or row.get("status", "executed") not in ("executed", "resting", "canceled", "expired")
        ):
            raise ValueError("Contradictory sale identity")
        if any(k in row for k in ("outcome_side", "book_side", "action", "side")):
            opposite = "no" if request["side"] == "yes" else "yes"
            if order_outcome(row) != opposite or str(row.get("action", "sell")).lower() != "sell":
                raise ValueError("Conflicting sale direction")

    def quantity(name):
        values = {
            hundredths(record[field])
            for record in (order, reply)
            for field in (name, name + "_fp")
            if field in record
        }
        if len(values) != 1 or not (name in order or name + "_fp" in order):
            raise ValueError("Missing or inconsistent sale quantity")
        return values.pop()

    filled, remaining = quantity("fill_count"), quantity("remaining_count")
    requested = hundredths(request["count"])
    status = order.get("status")
    ioc = reply.get("reduce_only_ioc", False)
    tif = "immediate_or_cancel" if ioc else "good_till_canceled"
    for key in ("average_fill_price", "average_fee_paid", "ts_ms"):
        if key in reply and (key not in order or reply[key] != order[key]):
            raise ValueError("Conflicting sale details")
    if any(key in order for key in ("average_fill_price", "average_fee_paid")) and not filled:
        raise ValueError("Unfilled sale with an average fill")
    for row in (order, reply):
        if row.get("time_in_force", tif) != tif:
            raise ValueError("Unexpected time in force")
        for key in ("initial_count", "initial_count_fp"):
            if key in row:
                initial = hundredths(row[key])
                if not filled + remaining <= initial <= requested or (not at_most and initial != requested):
                    raise ValueError("Unexpected sale amount")
    if (
        reply.get("status", status) != status
        or order.get("reduce_only_ioc", ioc) != ioc
        or filled > requested
        or (status == "resting" and (not remaining or ioc))
        or (status in ("executed", "canceled", "expired") and remaining)
    ):
        raise ValueError("Impossible sale response")
    if ioc or status in ("canceled", "expired"):
        if remaining:
            raise ValueError("Final sale has a remaining quantity")
    elif filled + remaining > requested or (not at_most and filled + remaining != requested):
        raise ValueError("Sale does not account for the requested quantity")
    return filled, remaining


def sale_price(order: dict, side: str, limit: float) -> float:
    """Use the reported YES-book average when present, otherwise the limit estimate."""
    if not 0 < limit < 1 or side not in ("YES", "NO"):
        raise ValueError("Invalid exit limit")
    if "average_fill_price" not in order:
        return limit
    raw = order["average_fill_price"]
    if not isinstance(raw, str) or not re.fullmatch(r"0\.[0-9]{1,12}", raw):
        raise ValueError("Invalid average fill price")
    yes = Decimal(raw)
    with localcontext(Context(prec=36)):
        price = yes if side == "YES" else Decimal(1) - yes
    if not Decimal(str(limit)) <= price < 1:
        raise ValueError("Fill contradicts the sale limit")
    return float(price)
