"""Cross-check contract and price units without trusting a preferred alias.

https://docs.kalshi.com/getting_started/fixed_point_migration
"""

from decimal import Decimal

from kalshi_toolbox.utils.balances import fixed_amount, fixed_count, money_math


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


def book_price(raw: object) -> Decimal:
    """Check a single quoted price before normalizing any trailing zeros.

    This limit does not apply to a weighted average, accumulated cost or fee.
    """
    value = fixed_amount(raw)
    if value.as_tuple().exponent < -4:
        raise ValueError("invalid book price")
    return value


def execution_prices(row: dict) -> tuple[Decimal | None, Decimal | None]:
    """Check raw execution precision before a matching cents field can hide it."""
    for field in ("yes_price_dollars", "no_price_dollars"):
        if field in row:
            book_price(row[field])
    return resting_prices(row)


def require_order_units(row: dict) -> None:
    """Legacy units may corroborate a GET. Never discard a supplied field silently."""
    for key in ("initial_count", "fill_count", "remaining_count"):
        if key in row:
            if key + "_fp" not in row:
                raise ValueError("missing fixed-point order quantity")
            reported_contracts(row, key)
    for side in ("yes", "no"):
        if side + "_price" in row and side + "_price_dollars" not in row:
            raise ValueError("missing fixed-point order price")
    execution_prices(row)
