"""Consistent market, quantity and commitment checks for portfolio reads."""

from decimal import Decimal

from kalshi_toolbox.utils.balances import fixed_amount, fixed_count, money_math
from kalshi_toolbox.utils.order_evidence import (
    direction,
    identifier,
    position_size,
    require_primary,
)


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


def holding_cost(row: dict, ticker: str) -> tuple[Decimal, Decimal]:
    """Absolute count and dollar basis for an entry cap. Use face value if absent."""
    if "position_fp" not in row and type(row.get("position")) in (str, int):
        row = dict(row, position_fp=str(row["position"]))
    size = position_size(row, ticker).copy_abs()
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


def _contracts(row: dict, key: str) -> Decimal | None:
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
    left = _contracts(row, "remaining_count")
    initial = _contracts(row, "initial_count")
    filled = _contracts(row, "fill_count")
    if not left or (initial is not None and money_math().add(left, filled or 0) > initial):
        raise ValueError("inconsistent resting quantity")
    if not any(k in row for k in ("book_side", "outcome_side", "side", "action")):
        return None, left
    try:
        return direction(row), left
    except (TypeError, KeyError):
        raise ValueError("invalid order direction") from None


def _limit(row: dict, side: str) -> Decimal | None:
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


def resting_cost(row: dict) -> tuple[Decimal, Decimal]:
    """Never infer a discounted commitment from incomplete order evidence."""
    outcome, size = resting_terms(row)
    yes, no = _limit(row, "yes"), _limit(row, "no")
    context = money_math()
    if yes is not None and no is not None and context.add(yes, no) != 1:
        raise ValueError("conflicting price legs")
    limit = {"yes": yes, "no": no}.get(outcome)
    return size, context.multiply(size, limit if limit is not None else Decimal(1))
