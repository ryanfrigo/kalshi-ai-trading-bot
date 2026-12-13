"""A strategy file for the backtester: the follow-the-book baseline.

    python cli.py backtest --strategy examples/07_backtest_strategy.py

A strategy file is any Python file with a `decide(market)` function. The
backtester calls it once per market per daily snapshot and sends each order it
returns through the same guards as a live order, against a simulated exchange.

This baseline buys the favorite and claims the price is exactly right. It has
no edge by construction, so it should lose about the fee and the spread. Use it
as the bar: a strategy that cannot beat this one has not found anything.

`decide` must depend only on the `market` row it is given. The same function
runs live in `examples/06_custom_bot.py` once you have a reason to trust it.
"""
from datetime import datetime
from typing import Optional

MIN_PRICE, MAX_PRICE = 0.60, 0.90    # only clear favorites
MIN_VOLUME_24H = 1000                # contracts; skip dead books
MAX_DAYS_TO_CLOSE = 7                # so results arrive while the corpus is still short


def days_to_close(market: dict) -> float:
    try:
        close = datetime.fromisoformat(market["close"].replace("Z", "+00:00"))
        now = datetime.fromisoformat(market["ts"].replace("Z", "+00:00"))
    except (KeyError, ValueError, AttributeError):
        return float("inf")
    return (close - now).total_seconds() / 86400


def decide(market: dict) -> Optional[dict]:
    if (market.get("vol24") or 0) < MIN_VOLUME_24H:
        return None
    if not 0 < days_to_close(market) <= MAX_DAYS_TO_CLOSE:
        return None
    for side in ("yes", "no"):
        ask = market.get(f"{side}_ask")
        if ask is not None and MIN_PRICE <= ask <= MAX_PRICE:
            return {"side": side, "est_prob": ask, "rationale": "baseline: the book is right"}
    return None
