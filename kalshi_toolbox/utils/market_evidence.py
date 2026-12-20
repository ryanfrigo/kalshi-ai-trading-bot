"""Checks for a single public market response and a finalized payout.

https://docs.kalshi.com/getting_started/market_lifecycle
https://docs.kalshi.com/api-reference/market/get-market
"""

import re

from kalshi_toolbox.utils.account_pages import clean_response


def market_for_ticker(reply: object, ticker: str) -> dict:
    """Refuse partial, conflicting or misrouted responses before pricing an order."""
    if not clean_response(reply) or not clean_response(reply.get("market")):
        raise ValueError("Invalid market response")
    market = reply["market"]
    if (not isinstance(ticker, str) or not ticker or market.get("ticker") != ticker
            or not isinstance(market.get("status"), str)):
        raise ValueError("Unmatched market")
    for field in ("ticker", "status", "result", "close_time", "settlement_value_dollars",
                  "yes_ask_size_fp", "no_ask_size_fp",
                  "yes_bid_dollars", "no_bid_dollars", "yes_bid", "no_bid",
                  "yes_ask_dollars", "no_ask_dollars", "yes_ask", "no_ask"):
        if field in reply and (field not in market or reply[field] != market[field]):
            raise ValueError("Conflicting market evidence")
    return market


def _units(value: object) -> int:
    """Return ten-thousandths of a dollar without rounding."""
    if type(value) not in (str, int, float) or not re.fullmatch(
        r"(?:0(?:\.[0-9]{1,4})?|1(?:\.0{1,4})?)", str(value)
    ):
        raise ValueError("Invalid dollar amount")
    whole, _, fraction = str(value).partition(".")
    return int(whole) * 10000 + int(fraction.ljust(4, "0"))


def exit_bids(market: dict) -> tuple[float, float]:
    """Check both bid formats. A missing or zero bid cannot price a sale."""
    def bid(side: str) -> int:
        name = side + "_bid"
        cents = market.get(name, 0)
        if type(cents) is not int or not 0 <= cents <= 100:
            raise ValueError("Invalid bid in cents")
        if name + "_dollars" not in market:
            return cents * 100
        units = _units(market[name + "_dollars"])
        if name in market and units != cents * 100:
            raise ValueError("Inconsistent bid")
        return units

    yes, no = bid("yes"), bid("no")
    if yes + no > 10000:
        raise ValueError("Crossed bids")
    return yes / 10000, no / 10000


def settlement_price(side: str, result: object, value: object, status: object) -> float | None:
    """Return a final payout in dollars on the held side, or wait for better evidence."""
    if not isinstance(status, str) or status.strip().lower() != "finalized":
        return None
    if not isinstance(result, str) or side not in ("YES", "NO"):
        return None
    result = result.strip().lower()
    if result not in ("yes", "no", "scalar"):
        return None
    try:
        amount = None if value is None else _units(value)
    except ValueError:
        return None
    if result in ("yes", "no"):
        expected = int(result == "yes")
        if amount is not None and amount != expected * 10000:
            return None
        return float(expected if side == "YES" else 1 - expected)
    if amount is None:
        return None
    return (amount if side == "YES" else 10000 - amount) / 10000
