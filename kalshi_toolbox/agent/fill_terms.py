"""Check supplied fills against a saved order without inferring missing executions.

Attribution can see part of an order. Reconciliation separately requires a
complete quantity. Never use a rounded journal display price as an exact cost.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from decimal import Decimal
from typing import NamedTuple

from kalshi_toolbox.utils.balances import (
    exact_amounts,
    fixed_amount,
    fixed_count,
    require_whole_alias,
)
from kalshi_toolbox.utils.exposure import resting_prices
from kalshi_toolbox.utils.order_evidence import (
    direction,
    identifier,
    require_primary_subaccount,
)
from kalshi_toolbox.utils.pagination import successful_read


class Fill(NamedTuple):
    order: str
    ticker: str
    exchange: int | None
    direction: str
    quantity: Decimal
    request: str | None
    trade: str | None
    taker: bool | None
    yes_price: Decimal | None
    fee: Decimal | None
    created: datetime | None
    second: int | None


# datetime.fromisoformat accepts arbitrary separators and can silently lose
# precision. Do not collapse two executions into the same instant.
_STAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-5][0-9])"
)


def execution_time(raw: str) -> datetime:
    if isinstance(raw, str) and _STAMP.fullmatch(raw):
        try:
            return datetime.fromisoformat(raw).astimezone(timezone.utc)
        except (ValueError, OverflowError):
            pass
    raise ValueError("invalid execution timestamp")


@exact_amounts()
def read_fill(row: dict) -> Fill:
    if not isinstance(row, dict) or not successful_read(row):
        raise ValueError("invalid fill")
    require_primary_subaccount(row)
    ticker = identifier(row.get("ticker", row.get("market_ticker")))
    exchange = row.get("exchange_index")
    qty = fixed_count(row["count_fp"])
    require_whole_alias(row, "count", qty, 1)
    request = identifier(row["client_order_id"]) if "client_order_id" in row else None
    trade = identifier(row["trade_id"]) if "trade_id" in row else None
    fee = fixed_amount(row["fee_cost"]) if "fee_cost" in row else None
    # Check the original strings before a whole-cent alias can reduce precision.
    for field in ("yes_price_dollars", "no_price_dollars"):
        if field in row and fixed_amount(row[field]).as_tuple().exponent < -4:
            raise ValueError("invalid fill price")
    yes, no = resting_prices(row)
    if yes is None and no is not None:
        yes = 1 - no
    created = execution_time(row["created_time"]) if "created_time" in row else None
    second = int(created.replace(microsecond=0).timestamp()) if created else None
    if "ts" in row:
        if (
            type(row["ts"]) is not int
            or row["ts"] < 0
            or (second is not None and second != row["ts"])
        ):
            raise ValueError("invalid fill time")
        second = row["ts"]
    if (
        ("is_taker" in row and type(row["is_taker"]) is not bool)
        or row.get("market_ticker", ticker) != ticker
        or qty <= 0
        or ("exchange_index" in row and (type(exchange) is not int or exchange < 0))
    ):
        raise ValueError("invalid fill")
    # Keep optional execution evidence when removing archive overlap. A
    # repeated ID cannot hide an amended fee or a different transaction.
    return Fill(
        identifier(row["order_id"]),
        ticker,
        exchange,
        direction(row),
        qty,
        request,
        trade,
        row.get("is_taker"),
        yes,
        fee,
        created,
        second,
    )


def _check_amounts(
    receipt: dict,
    field: str,
    parts: list[Fill],
    amounts: list[tuple[Fill, Decimal]],
    quantity: Decimal,
    limit: Decimal | None = None,
) -> Decimal | None:
    """Known charges give a lower bound. Only a complete set must sum exactly."""
    complete = sum(fill.quantity for fill, _ in amounts) == quantity
    totals = []
    for role, taker in (("maker", False), ("taker", True)):
        key = f"{role}_{field}_dollars"
        if key not in receipt:
            continue
        expected = fixed_amount(receipt[key])
        # The unseen quantity and unknown roles could belong to either side.
        # A known taker fill, even without a price, cannot cover a maker gap.
        other = sum(part.quantity for part in parts if part.taker is (not taker))
        known = [(fill.quantity, amount) for fill, amount in amounts if fill.taker is taker]
        room = quantity - other - sum(count for count, _ in known)
        missing = expected - sum(value for _, value in known)
        if missing < 0 or (not room and missing):
            raise ValueError("conflicting maker or taker amount")
        if field == "fill_cost" and room:
            if missing >= room or (limit is not None and missing > limit * room):
                raise ValueError("buy cost exceeds possible quantity")
            if not missing and any(p.taker is taker and p.yes_price is None for p in parts):
                raise ValueError("missing cost for a known fill")
        totals.append(expected)
    if len(totals) != 2:
        return None
    expected = totals[0] + totals[1]
    reported = sum(amount for _, amount in amounts)
    if reported > expected or (complete and reported != expected):
        raise ValueError("conflicting execution total")
    return expected


@exact_amounts()
def check_execution(record: dict, parts: list[Fill]) -> Decimal:
    """Check an already identified, validated order and return observed quantity."""
    quantity = fixed_count(str(record["count"]))
    observed = sum((fill.quantity for fill in parts), Decimal(0))
    if observed > quantity:
        raise ValueError("excess fill quantity")
    if not observed:
        return observed

    receipt = record.get("terminal_receipt", {})
    side = record["side"]
    buy = record["action"] == "buy"
    # A legacy price could be an average. Only use a stated limit.
    yes, no = resting_prices(receipt)
    limit = yes if side == "yes" else no
    if limit is None and ("order_type" in record or "requested_price" in record):
        limit = fixed_amount(str(record.get("requested_price", record["price"])))
    costs = []
    fees = []
    for fill in parts:
        if fill.fee is not None:
            fees.append((fill, fill.fee))
        if fill.yes_price is None:
            continue
        price = fill.yes_price if side == "yes" else 1 - fill.yes_price
        if limit is not None and (price > limit if buy else price < limit):
            raise ValueError("fill outside order limit")
        costs.append((fill, price * fill.quantity))

    _check_amounts(receipt, "fees", parts, fees, quantity)
    if buy:
        expected = _check_amounts(receipt, "fill_cost", parts, costs, quantity, limit)
    elif "average_fill_price" in receipt:
        # A sale's buy-side cost fields do not prove what the seller received.
        average = fixed_amount(receipt["average_fill_price"])
        expected = quantity * (average if side == "yes" else 1 - average)
    else:
        expected = None

    if expected is not None:
        remaining = quantity - sum(fill.quantity for fill, _ in costs)
        rest = expected - sum(amount for _, amount in costs)
        if not remaining and rest:
            raise ValueError("execution value disagrees with receipt")
        if remaining and (
            not 0 < rest < remaining
            or (
                limit is not None
                and (rest > limit * remaining if buy else rest < limit * remaining)
            )
        ):
            raise ValueError("unpriced remainder cannot match receipt")
    return observed
