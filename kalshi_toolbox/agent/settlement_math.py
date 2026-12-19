"""Reconcile one-sided $1 binary cash flows and split proceeds by contract count."""

from __future__ import annotations

import re
from decimal import Decimal
from fractions import Fraction

from kalshi_toolbox.utils.balances import fixed_count

_SCALE = 1_000_000


def _number(value: object, places: int) -> Fraction:
    # Legacy JSON numbers can render as e.g. 1e-06. Bound the exponent before
    # converting to Fraction, even for a zero with a very large negative scale.
    if (
        type(value) not in (int, float, str)
        or len(str(value)) > 40
        or isinstance(value, str)
        and not re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", value)
    ):
        raise ValueError("Invalid ledger amount")
    number = Decimal(str(value))
    if not number.is_finite() or not -places <= number.as_tuple().exponent <= 16:
        raise ValueError("Invalid ledger precision")
    if number.copy_abs() >= 10**17:
        raise ValueError("Invalid ledger amount")
    return Fraction(number)


def binary_cash(row: dict) -> tuple[Fraction, Fraction, Fraction]:
    """Validate a normalized single-side cash identity before assigning P&L."""
    if (
        row.get("mixed_sides", False) is not False
        or row["held_side"] not in ("yes", "no")
        or row["result"] not in ("yes", "no")
    ):
        raise ValueError("Expected a single binary side")
    won = row["held_side"] == row["result"]
    count = Fraction(fixed_count(str(row["count"])))
    cost, fee, payout, pnl = (_number(row[key], 6) for key in ("cost", "fee", "revenue", "pnl"))
    if (
        not 0 < cost < count
        or fee < 0
        or row.get("won", won) is not won
        or payout != (count if won else 0)
        or payout - cost - fee != pnl
    ):
        raise ValueError("Settlement amounts disagree")
    return count, cost, pnl


def estimated_cost(row: dict, quantity: Fraction) -> Fraction:
    """A legacy journal average. Guarded orders use exact terminal costs."""
    price = _number(row["price"], 24)
    if not 0 < price < 1:
        raise ValueError("Invalid historical price")
    return quantity * price


def split_cash(row: dict, lots: dict[str, tuple[Fraction, Fraction]]) -> dict[str, float]:
    """Use largest remainders with an order-ID tie break for both gains and losses."""
    count, cost, pnl = binary_cash(row)
    entries = sum(entry for _, entry in lots.values())
    # Legacy journals stored averages as floats. A billionth of a dollar is
    # far below the smallest dollar unit in the settlement.
    if sum(q for q, _ in lots.values()) != count or abs(entries - cost) > Fraction(1, 10**9):
        raise ValueError("Journal cannot explain the settled position")

    # Distribute any historical average noise by quantity as well, so the
    # ideal shares add to the observed cash total before integer rounding.
    net = entries + pnl
    parts = {}
    residuals = []
    for oid, (quantity, entry) in lots.items():
        exact = (net * quantity / count - entry) * _SCALE
        whole = exact.numerator // exact.denominator
        parts[oid] = whole
        residuals.append((whole - exact, oid))
    remaining = int(pnl * _SCALE) - sum(parts.values())
    if not 0 <= remaining < len(parts):
        raise ValueError("Invalid allocation remainder")
    for _, oid in sorted(residuals)[:remaining]:
        parts[oid] += 1

    # Existing journal readers expect JSON numbers. Refuse a conversion if
    # another read of that number would silently move a microdollar.
    amounts = {oid: units / _SCALE for oid, units in parts.items()}
    if any(_number(amount, 6) * _SCALE != parts[oid] for oid, amount in amounts.items()):
        raise ValueError("Journal cannot represent settlement split")
    return amounts
