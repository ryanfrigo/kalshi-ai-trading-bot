"""Read the current public Kalshi orderbook_fp format without an API client.

See https://docs.kalshi.com/getting_started/orderbook_responses. Both ladders
are bids. The order size on a YES ask belongs to the corresponding NO bid.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from kalshi_toolbox.workbench import Quote


BOOK_ISSUES = {
    "empty_book": "both bid ladders empty",
    "missing_yes_bids": "missing YES bids (NO ask unavailable)",
    "missing_no_bids": "missing NO bids (YES ask unavailable)",
    "ask_above_99c": "ask above 99¢",
    "unspecified": "book unavailable without detail",
}


class Unavailable(ValueError):
    """No usable two-sided snapshot for this whole-cent simulator."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(BOOK_ISSUES[code])


@dataclass(frozen=True)
class Top:
    """Ask prices in ten-thousandths of a dollar and sizes in hundredths."""

    yes_ticks: int
    no_ticks: int
    yes_hundredths: int
    no_hundredths: int

    def __post_init__(self):
        asks = (self.yes_ticks, self.no_ticks)
        if any(type(a) is not int or not 1 <= a <= 9900 for a in asks) or sum(asks) <= 10000:
            raise ValueError("Invalid or crossed ask prices")
        depths = (self.yes_hundredths, self.no_hundredths)
        if any(type(n) is not int or not 0 <= n < 10**11 for n in depths):
            raise ValueError("Invalid visible quantity")

    @property
    def adjusted(self) -> bool:
        return any(
            n % 100
            for n in (self.yes_ticks, self.no_ticks, self.yes_hundredths, self.no_hundredths)
        )

    @property
    def quote(self) -> Quote:
        # Charge at least the native ask. Never promise fractional liquidity.
        return Quote(
            (self.yes_ticks + 99) // 100,
            (self.no_ticks + 99) // 100,
            self.yes_hundredths // 100,
            self.no_hundredths // 100,
        )


def _best(levels: object) -> tuple[int, int] | None:
    if not isinstance(levels, list):
        raise ValueError("Expected a bid ladder")
    previous = 0
    best = None
    for level in levels:
        if not isinstance(level, list) or len(level) != 2:
            raise ValueError("Expected a bid price and size")
        price, size = level
        if not isinstance(price, str) or not re.fullmatch(r"0\.[0-9]{1,4}", price):
            raise ValueError("Expected fixed-point bid dollars")
        if not isinstance(size, str) or not re.fullmatch(
            r"(0|[1-9][0-9]{0,8})(\.[0-9]{1,2})?", size
        ):
            raise ValueError("Expected fixed-point contract quantity")
        ticks = int(price[2:].ljust(4, "0"))
        whole, _, fraction = size.partition(".")
        hundredths = int(whole) * 100 + int(fraction.ljust(2, "0"))
        if ticks <= previous or hundredths < 1:
            raise ValueError("Bids must be positive and strictly increasing with positive sizes")
        previous = ticks
        best = ticks, hundredths
    return best


def read_book(response: object) -> Top:
    """Reject stale schemas, duplicate levels, crossed books and missing sides."""
    book = response.get("orderbook_fp") if isinstance(response, dict) else None
    if not isinstance(book, dict):
        raise ValueError("Expected orderbook_fp")
    yes = _best(book.get("yes_dollars"))
    no = _best(book.get("no_dollars"))
    if yes is None and no is None:
        raise Unavailable("empty_book")
    if yes is None:
        raise Unavailable("missing_yes_bids")
    if no is None:
        raise Unavailable("missing_no_bids")
    if yes[0] + no[0] >= 10000:
        raise ValueError("Locked or crossed book")
    if min(yes[0], no[0]) < 100:
        raise Unavailable("ask_above_99c")
    return Top(10000 - no[0], 10000 - yes[0], no[1], yes[1])
