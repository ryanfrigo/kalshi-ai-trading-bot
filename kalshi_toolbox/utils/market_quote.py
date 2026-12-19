"""Strict one-dollar binary quote evidence for previews, paper and order guards.

https://docs.kalshi.com/api-reference/market/get-market
https://docs.kalshi.com/getting_started/fixed_point_migration
"""

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Context, Decimal

from kalshi_toolbox.utils.balances import fixed_amount, fixed_count, whole_cent_limit
from kalshi_toolbox.utils.order_evidence import identifier, order_path_id
from kalshi_toolbox.utils.orderbook import read_book

FRESH_SECONDS = 60


def _timestamp(value: object) -> datetime:
    if not isinstance(value, str) or "T" not in value or len(value) > 50:
        raise ValueError("Missing market time")
    stamp = datetime.fromisoformat(
        value.removesuffix("Z") + ("+00:00" if value.endswith("Z") else "")
    )
    if stamp.utcoffset() is None:
        raise ValueError("Expected a timezone-aware market time")
    return stamp


def _whole_alias(row: dict, name: str, exact: Decimal, factor: int) -> None:
    if name in row:
        old = row[name]
        if type(old) is not int or old != Context(prec=26).multiply(exact, factor):
            raise ValueError("Conflicting legacy market amount")


def _price(row: dict, name: str) -> Decimal:
    value = fixed_amount(row.get(name + "_dollars"))
    if not 0 <= value <= 1 or value.as_tuple().exponent < -4:
        raise ValueError("Invalid dollar quote")
    _whole_alias(row, name, value, 100)
    return value


def _size(row: dict, name: str, opposite: str) -> Decimal:
    value = fixed_count(row.get(name + "_size_fp"))
    other = opposite + "_size_fp"
    if other in row and fixed_count(row[other]) != value:
        raise ValueError("Conflicting quote sizes")
    for key in (name, opposite):
        _whole_alias(row, key + "_size", value, 1)
    return value


@dataclass(frozen=True)
class MarketQuote:
    ticker: str
    yes_bid: Decimal
    yes_ask: Decimal
    no_bid: Decimal
    no_ask: Decimal
    bid_size: Decimal
    ask_size: Decimal
    close: datetime
    expiry: datetime
    quoted_at: datetime | None
    read_started: float

    def current(self) -> bool:
        now = datetime.now(timezone.utc)
        return (
            0 <= time.monotonic() - self.read_started <= FRESH_SECONDS
            and min(self.close, self.expiry) > now
            and (
                self.quoted_at is None
                or abs((now - self.quoted_at).total_seconds()) <= FRESH_SECONDS
            )
        )

    def at_touch(self, side: str, action: str) -> Decimal | None:
        """YES bids supply NO asks. Visible quantity is never a fill guarantee."""
        if side not in ("yes", "no") or action not in ("buy", "sell"):
            raise ValueError("Invalid quote direction")
        bid = action == "sell"
        if side == "yes":
            units = self.bid_size if bid else self.ask_size
            price = self.yes_bid if bid else self.yes_ask
        else:
            units = self.ask_size if bid else self.bid_size
            price = self.no_bid if bid else self.no_ask
        return price if units > 0 and 0 < price < 1 else None


def active_quote(row: dict, ticker: str, *, started: float | None = None) -> MarketQuote:
    """Never use display defaults, mixed tickers or guesses about missing fields."""
    if (
        not isinstance(row, dict)
        or row.get("ticker") != identifier(ticker)
        or row.get("market_ticker", ticker) != ticker
        or row.get("status") != "active"
        or row.get("market_type") != "binary"
        or row.get("result") not in (None, "")
        or row.get("settlement_ts") not in (None, "")
        or row.get("mve_collection_ticker")
        or row.get("mve_selected_legs")
        or fixed_amount(row.get("notional_value_dollars")) != 1
    ):
        raise ValueError("Expected an active binary dollar market")
    identifier(row.get("event_ticker"))
    _whole_alias(row, "notional_value", Decimal(1), 100)
    close = _timestamp(row.get("close_time"))
    expiry = _timestamp(row.get("latest_expiration_time", row.get("expiration_time")))
    if "open_time" in row and _timestamp(row["open_time"]) > datetime.now(timezone.utc):
        raise ValueError("Market is not open")
    clocks = {_timestamp(row[k]) for k in ("quote_time", "quote_timestamp") if k in row}
    if len(clocks) > 1:
        raise ValueError("Inconsistent quote time")
    yb, ya, nb, na = (_price(row, k) for k in ("yes_bid", "yes_ask", "no_bid", "no_ask"))
    math = Context(prec=10)
    if yb >= ya or math.add(yb, na) != 1 or math.add(ya, nb) != 1 or min(ya, na) >= Decimal("0.99"):
        raise ValueError("Inconsistent or unavailable dollar quotes")
    quote = MarketQuote(
        ticker,
        yb,
        ya,
        nb,
        na,
        _size(row, "yes_bid", "no_ask"),
        _size(row, "yes_ask", "no_bid"),
        close,
        expiry,
        next(iter(clocks), None),
        time.monotonic() if started is None else started,
    )
    if not quote.current():
        raise ValueError("Market outside observation window")
    return quote


def market_row(payload: object, ticker: str) -> dict:
    """Check both the response envelope and its single market before use."""
    if (
        not isinstance(payload, dict)
        or "error" in payload
        or any(payload[k] != ticker for k in ("ticker", "market_ticker") if k in payload)
        or not isinstance(row := payload.get("market"), dict)
        or row.get("ticker") != ticker
        or row.get("market_ticker", ticker) != ticker
    ):
        raise ValueError("Unverified market identity")
    return row


async def fetch_active_quote(client, ticker: str) -> MarketQuote:
    """Include the request and any retries in the local time budget."""
    started = time.monotonic()
    payload = await client.get_market(ticker)
    return active_quote(market_row(payload, ticker), ticker, started=started)


@dataclass(frozen=True)
class ExitBid:
    quote: MarketQuote
    cents: int
    size: Decimal


async def fetch_exit_bid(client, ticker: str, side: str) -> ExitBid:
    """Match one binary market quote to the held side of a fresh depth snapshot.

    The client accepts only whole cents. Never lower a floor to force a sale.
    The caller still needs to guard the observation through dispatch.
    """
    if side not in ("yes", "no"):
        raise ValueError("Invalid held side")
    quote = await fetch_active_quote(client, order_path_id(ticker))
    return await confirm_exit_bid(client, quote, side)


async def confirm_exit_bid(client, quote: MarketQuote, side: str) -> ExitBid:
    """Confirm a previously observed trigger without refreshing its time budget."""
    ticker = order_path_id(quote.ticker)
    if not quote.current():
        raise ValueError("Expired quote")
    price = quote.at_touch(side, "sell")
    cents = whole_cent_limit(price)
    if cents is None:
        raise ValueError("No supported bid")
    size = quote.bid_size if side == "yes" else quote.ask_size
    book = read_book(await client.get_orderbook(ticker, depth=1), ticker=ticker)
    bids = book.yes if side == "yes" else book.no
    if not bids or bids[-1] != (price, size) or not quote.current():
        raise ValueError("Bid unavailable or changed during review")
    return ExitBid(quote, cents, size)


@dataclass(frozen=True)
class EntryAsk:
    quote: MarketQuote
    cents: int
    size: Decimal


async def fetch_entry_ask(client, ticker: str, side: str) -> EntryAsk:
    """A binary ask is the opposite bid, with exactly the same quantity.

    The market reader already requires both quotes to sum to a dollar.
    Confirm the bid against depth before complementing it in integer cents.
    """
    if side not in ("yes", "no"):
        raise ValueError("Invalid entry side")
    bid = await fetch_exit_bid(client, ticker, "no" if side == "yes" else "yes")
    return EntryAsk(bid.quote, 100 - bid.cents, bid.size)
