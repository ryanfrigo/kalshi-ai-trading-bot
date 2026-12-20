"""Consistent market, quantity and commitment checks for portfolio reads."""

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal

from kalshi_toolbox.utils.balances import fixed_amount, fixed_count, money_math
from kalshi_toolbox.utils.order_evidence import (
    direction,
    identifier,
    position_size,
    require_primary,
)
from kalshi_toolbox.utils.pagination import fetch_all_pages


def matches_market(row: dict, ticker: str) -> bool:
    """Reject unidentified and contradictory rows before filtering by market."""
    if not isinstance(row, dict):
        raise ValueError("unidentified portfolio row")
    market = identifier(row.get("ticker"))
    if row.get("market_ticker", market) != market:
        raise ValueError("conflicting portfolio market")
    if market != identifier(ticker):
        return False
    require_primary(row)
    return True


def position_for(rows: list[dict], ticker: str) -> dict | None:
    matched = [row for row in rows if matches_market(row, ticker)]
    if len(matched) > 1:
        raise ValueError("duplicate market position")
    return matched[0] if matched else None


def holding_quantity(row: dict, ticker: str) -> Decimal:
    """Read a signed quantity from a current position or legacy cost record."""
    if "position_fp" not in row and type(row.get("position")) in (str, int):
        row = dict(row, position_fp=str(row["position"]))
    return position_size(row, ticker)


def holding_cost(row: dict, ticker: str) -> tuple[Decimal, Decimal]:
    """Absolute count and dollar basis for an entry cap. Use face value if absent."""
    size = holding_quantity(row, ticker).copy_abs()
    basis = size
    if "market_exposure_dollars" in row:
        basis = fixed_amount(row["market_exposure_dollars"])
    if "market_exposure" in row:
        old = row["market_exposure"]
        context = money_math()
        if type(old) is not int or old < 0 or old > context.multiply(size, 100):
            raise ValueError("invalid legacy position cost")
        if "market_exposure_dollars" in row and int(context.multiply(basis, 100)) != old:
            raise ValueError("conflicting position costs")
    if basis > size:
        raise ValueError("invalid position cost")
    return size, basis


def reported_contracts(row: dict, key: str) -> Decimal | None:
    """Read an optional order quantity, checking agreement of both unit formats."""
    value = fixed_count(row[key + "_fp"]) if key + "_fp" in row else None
    if key in row:
        raw = row[key]
        if type(raw) not in (str, int):
            raise ValueError("invalid contract count")
        legacy = fixed_count(str(raw))
        if value is not None and value != legacy:
            raise ValueError("conflicting contract counts")
        return legacy
    return value


def resting_terms(row: dict) -> tuple[str | None, Decimal]:
    """Both canonical directions must agree. Legacy rows may have no direction."""
    require_primary(row)
    if row.get("status", "resting") != "resting":
        raise ValueError("unexpected order state")
    left = reported_contracts(row, "remaining_count")
    initial = reported_contracts(row, "initial_count")
    filled = reported_contracts(row, "fill_count")
    if not left or (initial is not None and money_math().add(left, filled or 0) > initial):
        raise ValueError("inconsistent resting quantity")
    if not any(k in row for k in ("book_side", "outcome_side", "side", "action")):
        return None, left
    try:
        return direction(row), left
    except (TypeError, KeyError):
        raise ValueError("invalid order direction") from None


def reported_limit(row: dict, side: str) -> Decimal | None:
    """Validate a reported price leg, including whole-cent aliases when supplied."""
    key = side + "_price"
    raw = key + "_dollars"
    price = fixed_amount(row[raw]) if raw in row else None
    if key in row:
        cents = row[key]
        if type(cents) is not int or not 0 < cents < 100:
            raise ValueError("invalid legacy limit")
        if price is not None and money_math().multiply(price, 100) != cents:
            raise ValueError("conflicting limits")
        price = money_math().divide(cents, 100)
    if price is not None and not 0 < price < 1:
        raise ValueError("invalid order limit")
    return price


def resting_prices(row: dict) -> tuple[Decimal | None, Decimal | None]:
    """Check every reported price without inventing an absent leg."""
    yes, no = reported_limit(row, "yes"), reported_limit(row, "no")
    if yes is not None and no is not None and money_math().add(yes, no) != 1:
        raise ValueError("conflicting price legs")
    return yes, no


def resting_cost(row: dict) -> tuple[Decimal, Decimal]:
    """Never infer a discounted commitment from incomplete order evidence."""
    outcome, size = resting_terms(row)
    yes, no = resting_prices(row)
    limit = {"yes": yes, "no": no}.get(outcome)
    return size, money_math().multiply(size, limit if limit is not None else Decimal(1))


def evidence_key(rows: object) -> bytes:
    """Compare typed exchange fields in memory without retaining raw rows."""
    data = json.dumps(rows, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("ascii")).digest()


@dataclass(frozen=True, repr=False)
class SaleReview:
    ticker: str
    side: str
    available: Decimal
    position_key: bytes
    orders_key: bytes


async def available_to_sell(
    client, ticker: str, side: str, *, with_evidence: bool = False
) -> Decimal | SaleReview:
    """Held contracts less every open order that could consume the same side.

    A buy on the opposite leg and a sale of the held leg are equivalent.
    This snapshot cannot determine who owns the position or reserve a lot.
    """
    against = {"yes": "no", "no": "yes"}[side.lower()]
    if with_evidence:
        positions = await fetch_all_pages(
            client.get_positions, "market_positions", page_size=None, ticker=ticker
        )
        position = position_for(positions, ticker)
        signed = position_size(position, ticker) if position is not None else Decimal(0)
        if position is not None:
            holding_cost(position, ticker)  # Matching snapshots can still contain conflicting units.
        held = max(signed if side.lower() == "yes" else signed.copy_negate(), Decimal(0))
        position_key = evidence_key(position)
    else:
        held = await client._held_on_side(ticker, side)
    if type(held) not in (int, float, Decimal):
        raise ValueError("Unverified holding")
    net = fixed_count(str(held))
    rows = await fetch_all_pages(
        client.get_orders, "orders", page_size=None, ticker=ticker, status="resting"
    )
    seen = {}
    context = money_math()
    for row in rows:
        if not matches_market(row, ticker):
            continue
        oid = identifier(row.get("order_id"))
        if oid in seen:
            raise ValueError("Repeated resting order")
        seen[oid] = row
        size, _ = resting_cost(row)
        if direction(row) == against:
            net = context.subtract(net, size)
    if with_evidence:
        return SaleReview(ticker, side.lower(), net, position_key, evidence_key(seen))
    return net
