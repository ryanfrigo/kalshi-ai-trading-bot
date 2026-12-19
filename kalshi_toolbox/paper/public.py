"""Credential-free public market reads and one-contract quote checks.

https://docs.kalshi.com/api-reference/market/get-market
https://docs.kalshi.com/getting_started/orderbook_responses
"""
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime

import httpx

from kalshi_toolbox.utils.balances import fixed_amount, fixed_count
from kalshi_toolbox.utils.strict_json import loads

_FRESH_SECONDS = 60
_TICKER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")


def check_ticker(ticker: str) -> str:
    if not isinstance(ticker, str) or not _TICKER.fullmatch(ticker):
        raise ValueError("Invalid paper market identifier")
    return ticker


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
            payload = bytearray()
            async for chunk in response.aiter_bytes():
                if len(payload) + len(chunk) > 1_048_576:
                    raise ValueError("Oversize market response")
                payload.extend(chunk)
            date = parsedate_to_datetime(response.headers.get("date", ""))
            if (date.utcoffset() is None or abs(time.time() - date.timestamp()) > _FRESH_SECONDS
                    or time.monotonic() - start > _FRESH_SECONDS
                    or not 0 <= int(response.headers.get("age", "0")) <= _FRESH_SECONDS):
                raise ValueError("Unverified market response time")
            data = loads(payload)
            row = data.get("market") if isinstance(data, dict) else None
            if not isinstance(row, dict) or row.get("ticker") != ticker:
                raise ValueError("Unverified market identity")
            return data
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


def _timestamp(value) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Missing market time")
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("Expected a timezone-aware market time")
    return stamp


def book(row: dict, ticker: str) -> Book:
    """Use current dollar asks and the corresponding displayed size, without guessing."""
    now = datetime.now(timezone.utc)
    if (row.get("ticker") != check_ticker(ticker) or row.get("status") != "active"
            or row.get("market_type") != "binary" or row.get("result") not in (None, "")
            or row.get("settlement_ts") or row.get("mve_collection_ticker") or row.get("mve_selected_legs")
            or fixed_amount(row.get("notional_value_dollars")) != 1):
        raise ValueError("Expected an active binary dollar market")
    title = row.get("title")
    rules = row.get("rules_primary") or row.get("rules")
    extra = row.get("rules_secondary") or ""
    if (not isinstance(title, str) or not title.strip() or not isinstance(rules, str)
            or not rules.strip() or not isinstance(extra, str)):
        raise ValueError("Missing market terms")
    close = _timestamp(row.get("close_time"))
    expiry = _timestamp(row.get("latest_expiration_time") or row.get("expiration_time"))
    if (min(close, expiry) <= now or (row.get("open_time") and _timestamp(row["open_time"]) > now)):
        raise ValueError("Market outside the observation window")
    clocks = {_timestamp(row[k]) for k in ("quote_time", "quote_timestamp") if k in row}
    quoted_at = next(iter(clocks), None)
    if len(clocks) > 1 or (quoted_at and abs((now - quoted_at).total_seconds()) > _FRESH_SECONDS):
        raise ValueError("Unverified quote time")
    yb, ya, nb, na = (fixed_amount(row.get(k + "_dollars"))
                      for k in ("yes_bid", "yes_ask", "no_bid", "no_ask"))
    if not (0 < yb < ya < 1 and yb + na == 1 and ya + nb == 1):
        raise ValueError("Inconsistent dollar quotes")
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
    terms = (ticker, check_ticker(row.get("event_ticker")), title, labels, rules, extra, close, expiry, details)
    # One NO ask consumes one YES bid. Size on the YES ask is irrelevant to NO.
    return Book(terms, question, "\n".join((rules, extra)).strip(), quoted_at,
                ya, na, fixed_count(row.get("yes_ask_size_fp")),
                fixed_count(row.get("yes_bid_size_fp")))
