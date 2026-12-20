"""Validate the legacy portfolio bot's sizing inputs before using them.

https://docs.kalshi.com/api-reference/portfolio/get-balance
"""

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
import math
import re


def _clean_row(row: object) -> bool:
    return isinstance(row, dict) and "error" not in row and "errors" not in row


def _cents(row: dict, key: str) -> int:
    """Use whole cents. A second representation must agree at that precision."""
    amount = row.get(key)
    if type(amount) is not int or not 0 <= amount < 2**53:
        raise ValueError("Invalid cents")
    dollars = key + "_dollars"
    if dollars in row:
        raw = row[dollars]
        if (not isinstance(raw, str) or not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,8})?", raw)
                or int(Decimal(raw) * 100) != amount):
            raise ValueError("Conflicting account amounts")
    return amount


def cash_cents(reply: dict) -> int:
    if not _clean_row(reply):
        raise ValueError("Invalid account response")
    return _cents(reply, "balance")


def valid_fractions(values) -> bool:
    """Validate before splitting, without silently scaling oversized allocations."""
    parts = tuple(values)
    return (all(not isinstance(v, bool) and isinstance(v, (int, float)) and 0 <= v <= 1 for v in parts)
            and sum(Decimal(str(v)) for v in parts) <= 1)


def budget_cents(dollars: float) -> int:
    if type(dollars) not in (int, float) or not 0 < dollars < 2**53 / 100:
        return 0
    return int(Decimal(str(dollars)) * 100)


def estimate_entry_cents(quantity: int, limit: float) -> int:
    """Gross at the proposed limit plus this project's general taker estimate."""
    if (type(quantity) is not int or not 0 < quantity < 2**53
            or type(limit) not in (int, float) or not 0 < limit < 1):
        raise ValueError("Invalid size or price")
    price = int((Decimal(str(limit)) * 100).to_integral_value(rounding=ROUND_CEILING))
    if not 1 <= price <= 99:
        raise ValueError("Invalid whole-cent limit")
    fee = (7 * quantity * price * (100 - price) + 9999) // 10000
    return quantity * price + fee


@dataclass(frozen=True)
class Funding:
    cash: int
    equity: int

    def split(self, *fractions: float) -> tuple[float, ...]:
        """Divide only available cents. The caller may leave cash unassigned."""
        if not valid_fractions(fractions):
            raise ValueError("Invalid allocation")
        return tuple(int(self.cash * Decimal(str(v))) / 100 for v in fractions)


async def read_funding(client) -> Funding:
    """Check a complete account page without logging the holdings."""
    account = await client.get_balance()
    cash = cash_cents(account)
    equity = cash + _cents(account, "portfolio_value")
    if equity >= 2**53:
        raise ValueError("Unsupported account amount")

    page = await client.get_positions()
    if (not _clean_row(page) or page.get("cursor") != ""
            or not ("market_positions" in page or "event_positions" in page)):
        raise ValueError("Incomplete account page")
    for name in ("market_positions", "event_positions"):
        rows = page.get(name, [])
        if not isinstance(rows, list) or not all(_clean_row(row) for row in rows):
            raise ValueError("Invalid position list")
    for row in page.get("event_positions", []):
        for key in ("event_exposure_dollars", "realized_pnl_dollars"):
            value = row.get(key, 0)
            if isinstance(value, bool) or not math.isfinite(float(value)):
                raise ValueError("Invalid event amount")
    return Funding(cash=cash, equity=equity)
