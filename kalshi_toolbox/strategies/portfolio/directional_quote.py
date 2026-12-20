"""The final price and per-position budget checks for directional suggestions."""

from dataclasses import dataclass
from fractions import Fraction

from kalshi_toolbox.utils.entry_receipts import entry_quote
from kalshi_toolbox.utils.funding import affordable_count, budget_cents, estimate_entry_cents


MIN_GROSS_EDGE_CENTS = 10


@dataclass(frozen=True)
class DirectionalQuote:
    limit_cents: int
    quantity: int
    estimated_debit_cents: int


def clears_margin(yes_forecast: float, side: str, yes_price: float) -> bool:
    """Compare forecast and price on the YES scale without float subtraction."""
    if (side not in ("YES", "NO") or type(yes_forecast) not in (float, int)
            or type(yes_price) not in (float, int)
            or not 0 <= yes_forecast <= 1 or not 0 < yes_price < 1):
        return False
    edge = Fraction(str(yes_forecast)) - Fraction(str(yes_price))
    return 100 * (edge if side == "YES" else -edge) >= MIN_GROSS_EDGE_CENTS


def directional_quote(
    reply: object, *, ticker: str, side: str, yes_forecast: float, budget_dollars: float,
) -> DirectionalQuote:
    """Price a proposed entry without credentials, account reads or order access.

    Both paths require the same gross forecast margin at the ask. Reserve the
    general taker fee inside the position budget. A missing size is unknown.
    Re-read the quote, cash and account state separately before any dispatch.
    """
    if side not in ("YES", "NO"):
        raise ValueError("Invalid side")
    quote = entry_quote(reply, ticker=ticker, side=side.lower())
    cents = quote.cents
    yes_cents = cents if side == "YES" else 100 - cents
    if not clears_margin(yes_forecast, side, yes_cents / 100):
        raise ValueError("Insufficient forecast margin at the ask")
    budget = budget_cents(budget_dollars)
    count = affordable_count(budget, cents)
    if count < 1:
        raise ValueError("Budget does not cover a contract and estimated fee")
    if quote.available is not None and quote.available < count:
        raise ValueError("Insufficient displayed size")
    debit = estimate_entry_cents(count, cents / 100)
    if debit > budget:
        raise ValueError("Estimated debit exceeds the position budget")
    return DirectionalQuote(cents, count, debit)
