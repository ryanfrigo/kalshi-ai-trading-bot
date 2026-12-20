"""Credential-free public market reads and one-contract quote checks.

https://docs.kalshi.com/api-reference/market/get-market
https://docs.kalshi.com/getting_started/orderbook_responses
"""
import re
import time
from contextlib import aclosing
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from email.utils import format_datetime, parsedate_to_datetime

import httpx

from kalshi_toolbox.utils.market_quote import FRESH_SECONDS, MarketQuote, active_quote, market_row
from kalshi_toolbox.utils.strict_json import loads

_TICKER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")


def check_ticker(ticker: str) -> str:
    if not isinstance(ticker, str) or not _TICKER.fullmatch(ticker):
        raise ValueError("Invalid paper market identifier")
    return ticker


@dataclass(frozen=True)
class _ReadTime:
    received: float
    date: float
    age: float

    def current(self) -> bool:
        elapsed = time.monotonic() - self.received
        return (0 <= elapsed <= FRESH_SECONDS - self.age
                and abs(time.time() - self.date) <= FRESH_SECONDS)


class _TimedReply(dict):
    """Keep local timing evidence separate from the untrusted market fields."""

    def __init__(self, data: dict, clock: _ReadTime):
        super().__init__(data)
        self.clock = clock


class PublicMarkets:
    """One fixed GET route. Never import exchange credentials or follow redirects."""

    def __init__(self, *, transport=None):
        self._http = httpx.AsyncClient(
            transport=transport, trust_env=False, follow_redirects=False, timeout=10
        )

    async def get_market(self, ticker: str) -> dict:
        uri = "https://external-api.kalshi.com/trade-api/v2/markets/" + check_ticker(ticker)
        start = time.monotonic()
        # Send a fresh request without merging cookies from previous responses.
        req = httpx.Request("GET", uri, headers={"Accept": "application/json", "Cache-Control": "no-cache"})
        response = await self._http.send(req, stream=True)
        try:
            response.raise_for_status()
            if response.status_code != 200 or "content-range" in response.headers:
                raise ValueError("Incomplete market response")
            payload = bytearray()
            async with aclosing(response.aiter_bytes()) as blocks:
                async for chunk in blocks:
                    if len(payload) + len(chunk) > 1_048_576:
                        raise ValueError("Oversize market response")
                    payload.extend(chunk)
            # Reject repeated clocks, trailing data and non-HTTP forms of a cache age.
            stamp = response.headers.get("date", "")
            date = parsedate_to_datetime(stamp)
            age = response.headers.get("age", "0")
            received = time.monotonic()
            now = time.time()
            if (date.utcoffset() is None or format_datetime(date, usegmt=True) != stamp
                    or not abs(now - date.timestamp()) <= FRESH_SECONDS
                    or not 0 <= received - start <= FRESH_SECONDS
                    or not re.fullmatch(r"[0-9]+", age) or int(age) > FRESH_SECONDS):
                raise ValueError("Unverified market response time")
            data = loads(payload)
            market_row(data, ticker)
            # Preserve the larger observed age even across wall clock corrections.
            prior = max(int(age), now - date.timestamp())
            return _TimedReply(data, _ReadTime(received, date.timestamp(), prior))
        finally:
            await response.aclose()

    async def close(self):
        await self._http.aclose()


@dataclass(frozen=True)
class Book:
    terms: tuple
    question: str
    rules: str
    quoted_at: datetime | None
    yes_ask: Decimal
    no_ask: Decimal
    yes_units: Decimal
    no_units: Decimal
    observation: MarketQuote | None = None
    clock: _ReadTime | None = None

    def current(self) -> bool:
        return (self.observation is not None and self.observation.current()
                and (self.clock is None or self.clock.current()))

    def confirms(self, earlier: "Book") -> bool:
        if self.terms != earlier.terms:
            return False
        if earlier.quoted_at is None:
            return True
        return self.quoted_at is not None and self.quoted_at >= earlier.quoted_at

    def ask(self, side: str) -> Decimal:
        return {"YES": self.yes_ask, "NO": self.no_ask}[side]

    def has_unit(self, side: str) -> bool:
        return {"YES": self.yes_units, "NO": self.no_units}[side] >= 1


def read_book(payload: dict, ticker: str, started: float) -> tuple[dict, Book]:
    """Carry the confirming request and HTTP age through the last local check."""
    row = market_row(payload, ticker)
    clock = payload.clock if isinstance(payload, _TimedReply) else None
    if clock is not None and not clock.current():
        raise ValueError("Expired market response")
    return row, book(row, ticker, started=started, clock=clock)


def book(row: dict, ticker: str, *, started: float | None = None,
         clock: _ReadTime | None = None) -> Book:
    """Use current dollar asks and the corresponding displayed size, without guessing."""
    quote = active_quote(row, check_ticker(ticker), started=started)
    if not 0 < quote.yes_bid < quote.yes_ask < 1:
        raise ValueError("Expected two-sided dollar quotes")
    title = row.get("title")
    rules = row.get("rules_primary") or row.get("rules")
    extra = row.get("rules_secondary") or ""
    if (not isinstance(title, str) or not title.strip() or not isinstance(rules, str)
            or not rules.strip() or not isinstance(extra, str)):
        raise ValueError("Missing market terms")
    labels = tuple(row.get(k) for k in ("subtitle", "yes_sub_title", "no_sub_title"))
    if any(item is not None and not isinstance(item, str) for item in labels):
        raise ValueError("Invalid contract label")
    pieces = [title]
    for prefix, value in zip(("", "YES · ", "NO · "), labels):
        if value and value.strip():
            pieces.append(prefix + value.strip())
    question = " | ".join(pieces)
    details = tuple(row.get(k) for k in ("strike_type", "floor_strike", "cap_strike",
                                         "custom_strike", "can_close_early", "early_close_condition"))
    terms = (ticker, check_ticker(row.get("event_ticker")), title, labels, rules, extra,
             quote.close, quote.expiry, details)
    # One NO ask consumes one YES bid. Size on the YES ask is irrelevant to NO.
    return Book(terms, question, "\n".join((rules, extra)).strip(), quote.quoted_at,
                quote.yes_ask, quote.no_ask, quote.ask_size, quote.bid_size, quote, clock)
