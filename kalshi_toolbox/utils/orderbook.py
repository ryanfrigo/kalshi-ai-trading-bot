"""Read the fixed-point binary REST book without rounding asks to whole cents.

https://docs.kalshi.com/api-reference/market/get-market-orderbook
"""

from dataclasses import dataclass
from decimal import Context, Decimal
from typing import Literal

from kalshi_toolbox.utils.balances import fixed_amount, fixed_count
from kalshi_toolbox.utils.pagination import successful_read

Level = tuple[Decimal, Decimal]


def _opposite(bid: Decimal) -> Decimal:
    # Four-place prices stay exact even when the host changes decimal precision.
    return Context(prec=9).subtract(1, bid)


@dataclass(frozen=True)
class OrderBook:
    """Bids in ascending price order. Each level carries a price and contract count."""

    yes: tuple[Level, ...]
    no: tuple[Level, ...]

    def asks(self, side: Literal["yes", "no"]):
        """Lowest ask first. The opposite side's size remains at its implied price."""
        if side not in ("yes", "no"):
            raise ValueError("Expected yes or no")
        for price, size in reversed(self.no if side == "yes" else self.yes):
            yield _opposite(price), size


def _levels(raw: object) -> tuple[Level, ...]:
    if not isinstance(raw, list):
        raise ValueError("Missing order book side")
    levels: list[Level] = []
    for pair in raw:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Expected a price and quantity")
        price, size = fixed_amount(pair[0]), fixed_count(pair[1])
        if not 0 < price < 1 or price.as_tuple().exponent < -4 or not size:
            raise ValueError("Invalid price or quantity")
        if levels and price <= levels[-1][0]:
            raise ValueError("Expected increasing bid levels")
        levels.append((price, size))
    return tuple(levels)


def read_book(ob: object, *, ticker: str | None = None) -> OrderBook:
    """Validate both sides and every supplied identity, even below the best bid."""
    if not isinstance(ob, dict) or not isinstance(fp := ob.get("orderbook_fp"), dict):
        raise ValueError("Expected a fixed-point book")
    if not successful_read(ob) or not successful_read(fp):
        raise ValueError("Order book returned an error")
    if "orderbook" in ob or "yes" in fp or "no" in fp:
        raise ValueError("Mixed order book formats")
    identities = [obj[key] for obj in (ob, fp) for key in ("ticker", "market_ticker") if key in obj]
    if ticker is not None:
        identities.append(ticker)
    if any(
        not isinstance(value, str) or not value or value != value.strip() or value != identities[0]
        for value in identities
    ):
        raise ValueError("Order book identity conflict")
    book = OrderBook(_levels(fp.get("yes_dollars")), _levels(fp.get("no_dollars")))
    if book.yes and book.no and book.yes[-1][0] >= _opposite(book.no[-1][0]):
        raise ValueError("Locked or crossed order book")
    return book


def best_book(ob: object, *, ticker: str | None = None) -> dict:
    """Best quoted prices in dollars. Depth counts price levels, not units or orders."""
    book = read_book(ob, ticker=ticker)
    yes = book.yes[-1][0] if book.yes else None
    no = book.no[-1][0] if book.no else None
    return {
        "yes_ask": float(_opposite(no)) if no is not None else None,
        "yes_bid": float(yes) if yes is not None else None,
        "no_ask": float(_opposite(yes)) if yes is not None else None,
        "no_bid": float(no) if no is not None else None,
        "depth_yes": len(book.yes),
        "depth_no": len(book.no),
    }
