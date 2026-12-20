"""Check a direct Kalshi V2 order receipt against the original request.

https://docs.kalshi.com/api-reference/orders/create-order-v2
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Context, Decimal, localcontext
import re

from kalshi_toolbox.utils.market_evidence import exit_bids, market_for_ticker


@dataclass(frozen=True)
class EntryReceipt:
    state: str
    order_id: str | None = None
    filled: str | None = None
    price: str | None = None  # Dollars per contract on the requested side
    fee: str | None = None  # Average fee per contract, absent means unknown
    remaining: str | None = None
    ts_ms: int | None = None


# A recovered order lookup and a direct placement have different contracts.
# Unknown or conflicting fields stay available for private reconciliation.
_FIELDS = frozenset({
    "order_id", "client_order_id", "fill_count", "remaining_count", "ts_ms",
    "average_fill_price", "average_fee_paid",
})


def _amount(value: object, *, count: bool = False) -> Decimal:
    pattern = r"[0-9]{1,16}(?:\.[0-9]{1,2})?" if count else r"[0-9](?:\.[0-9]{1,12})?"
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError("Expected fixed-point digits")
    return Decimal(value)


def entry_receipt(
    reply: object, *, client_order_id: str, side: str, requested: int, limit_cents: int
) -> EntryReceipt:
    """Directional buys always require an immediate-or-cancel result."""
    return direct_receipt(
        reply, client_order_id=client_order_id, side=side, requested=requested,
        limit_cents=limit_cents, action="buy", allow_resting=False,
    )


def direct_receipt(
    reply: object, *, client_order_id: str, side: str, requested: int,
    limit_cents: int, action: str, allow_resting: bool,
) -> EntryReceipt:
    """Never infer execution from an order ID, a lookup or a requested limit."""
    hold = EntryReceipt("review")
    if not isinstance(reply, dict) or type(allow_resting) is not bool or action not in ("buy", "sell"):
        return hold
    # The client tags a halt-exempt sell after forcing reduce-only IOC.
    if "reduce_only_ioc" in reply:
        if action != "sell" or reply["reduce_only_ioc"] is not True:
            return hold
        allow_resting = False
        reply = {k: v for k, v in reply.items() if k != "reduce_only_ioc"}
    row = reply.get("order", reply)
    if not isinstance(row, dict) or not row.keys() <= _FIELDS:
        return hold
    for key, value in reply.items():
        if key != "order" and (key not in row or type(row[key]) is not type(value) or row[key] != value):
            return hold
    oid = row.get("order_id")
    stamp = row.get("ts_ms")
    if (
        not isinstance(oid, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", oid)
        or not isinstance(client_order_id, str) or not client_order_id
        or row.get("client_order_id") != client_order_id
        or type(stamp) is not int or not 0 < stamp < 2**63
        or side not in ("YES", "NO")
        or type(requested) is not int or not 0 < requested < 2**53
        or type(limit_cents) is not int or not 1 <= limit_cents <= 99
    ):
        return hold
    try:
        filled = _amount(row.get("fill_count"), count=True)
        remaining = _amount(row.get("remaining_count"), count=True)
        with localcontext(Context(prec=36)):
            if (
                filled > requested or Decimal(str(float(filled))) != filled
                or Decimal(str(float(remaining))) != remaining
                or (allow_resting and filled + remaining != requested)
                or (not allow_resting and remaining != 0)
            ):
                return hold
        if not filled:
            if "average_fill_price" in row or "average_fee_paid" in row:
                return hold
            return EntryReceipt(
                "resting" if remaining else "unfilled", oid, row["fill_count"],
                remaining=row["remaining_count"], ts_ms=stamp,
            )
        # Both bid and ask use the YES book. Store the held leg's price.
        with localcontext(Context(prec=36)):
            average = _amount(row.get("average_fill_price"))
            price = average if side == "YES" else 1 - average
            if not 0 < price < 1:
                return hold
            if (price * 100 > limit_cents if action == "buy" else price * 100 < limit_cents):
                return hold
        if "average_fee_paid" in row and _amount(row["average_fee_paid"]) >= 1:
            return hold
    except ValueError:
        return hold
    state = "filled" if filled == requested else "partial"
    return EntryReceipt(
        "partial_resting" if remaining else state, oid, row["fill_count"],
        format(price, "f"), row.get("average_fee_paid"), row["remaining_count"], stamp,
    )


@dataclass(frozen=True)
class EntryQuote:
    cents: int  # The ask for the requested side
    available: int | None  # Whole contracts, when displayed
    yes_bid: float
    close: float | None  # Unix seconds


def entry_ask(data: object, *, ticker: str, side: str, count: int) -> int:
    """Check that the requested whole contracts fit any displayed size."""
    quote = entry_quote(data, ticker=ticker, side=side)
    if type(count) is not int or count < 0 or (quote.available is not None and quote.available < count):
        raise ValueError("Invalid order count or insufficient displayed size")
    return quote.cents


def entry_quote(data: object, *, ticker: str, side: str) -> EntryQuote:
    """Return the whole-cent ask and displayed whole contracts, if supplied."""
    market = market_for_ticker(data, ticker)
    if market["status"] not in ("active", "open") or side not in ("yes", "no"):
        raise ValueError("Inactive market or invalid side")
    close = None
    if "close_time" in market:
        value = market["close_time"]
        if not isinstance(value, str) or "T" not in value:
            raise ValueError("Invalid close time")
        deadline = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if deadline.tzinfo is None or deadline <= datetime.now(timezone.utc):
            raise ValueError("Unzoned or elapsed close time")
        close = deadline.timestamp()
    modern = any(key in market for key in ("yes_ask_dollars", "no_ask_dollars"))
    asks = {}
    for leg in ("yes", "no"):
        name = leg + "_ask"
        if modern:
            value = market.get(name + "_dollars")
            if type(value) not in (int, float, str):
                raise ValueError("Missing dollar ask")
            with localcontext(Context(prec=36)):
                cents = 100 * _amount(str(value))
            if cents != int(cents):
                raise ValueError("Sub-cent ask is unsupported")
            if name in market and (type(market[name]) is not int or market[name] != cents):
                raise ValueError("Conflicting asks")
            asks[leg] = int(cents)
        else:
            asks[leg] = market.get(name)
        if type(asks[leg]) is not int or not 1 <= asks[leg] <= 100:
            raise ValueError("Missing or invalid ask")
    if min(asks.values()) >= 99 or asks[side] > 99:
        raise ValueError("Unavailable ask")
    yes_bid, no_bid = exit_bids(market)
    if sum(asks.values()) < 100 or yes_bid > asks["yes"] / 100 or no_bid > asks["no"] / 100:
        raise ValueError("Crossed market")
    size = side + "_ask_size_fp"
    available = int(_amount(market[size], count=True)) if size in market else None
    return EntryQuote(asks[side], available, yes_bid, close)
