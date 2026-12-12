"""Kalshi trading-fee arithmetic.

Kalshi's general fee formula for an order that takes liquidity is

    fee = round_up_to_cent(rate * contracts * P * (1 - P))

with ``P`` the contract price in dollars and ``rate`` 0.07 for general markets.
The fee is rounded up once per order, not once per contract. Some series use a
different rate and some charge resting (maker) orders: read the fee schedule on
kalshi.com for the series you trade and pass its ``rate``.
"""

import math

__all__ = ["GENERAL_TAKER_RATE", "taker_fee"]

GENERAL_TAKER_RATE = 0.07


def taker_fee(count: float, price: float, rate: float = GENERAL_TAKER_RATE) -> float:
    """Total fee in dollars for an order of ``count`` contracts at ``price``.

    ``price`` is in dollars (0 to 1). The 1e-9 guards float noise on exact
    cents. Raises ValueError for NaN, a negative count or a price outside
    [0, 1], so a bad input cannot produce a negative fee.
    """
    if math.isnan(count) or math.isnan(price):
        raise ValueError(f"taker_fee: NaN input (count={count}, price={price})")
    if count < 0:
        raise ValueError(f"taker_fee: count must be >= 0, got {count}")
    if price < 0 or price > 1:
        raise ValueError(f"taker_fee: price must be in [0, 1], got {price}")
    if count == 0 or price == 0 or price == 1:
        return 0.0
    return math.ceil(rate * count * price * (1 - price) * 100 - 1e-9) / 100
