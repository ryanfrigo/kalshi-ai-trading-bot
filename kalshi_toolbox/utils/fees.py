"""Whole-cent estimate of Kalshi trading fees for planning and replay.

The estimate for one order that takes liquidity is

    fee = round_up_to_cent(rate * contracts * P * (1 - P))

with ``P`` the contract price in dollars and ``rate`` 0.07 for general markets.
We round up once per order. Exchange rounding, partial fills, series rates,
maker fees and credits can change the actual charge. Reconcile account results
from executed fees. See https://kalshi.com/docs/kalshi-fee-schedule.pdf
"""

import math

__all__ = ["GENERAL_TAKER_RATE", "taker_fee", "review_quote", "affordable_contracts"]

_TAKER_BPS = 700
GENERAL_TAKER_RATE = _TAKER_BPS / 10_000


def affordable_contracts(cash_cents: int, price_cents: int) -> int:
    """Most whole contracts covered by cash including a one-fill taker reserve.

    For integer cash and principal, principal + ceil(fee) <= cash exactly
    when principal + fee <= cash. Use integer units for the latter inequality.
    """
    if type(price_cents) is not int or not 1 <= price_cents <= 99:
        return 0
    if type(cash_cents) is not int or cash_cents <= 0:
        return 0
    scaled_fee = _TAKER_BPS * price_cents * (100 - price_cents)
    return cash_cents * 1_000_000 // (price_cents * 1_000_000 + scaled_fee)


def taker_fee(count: float, price: float, rate: float = GENERAL_TAKER_RATE) -> float:
    """Estimated fee in dollars for an order of ``count`` contracts at ``price``.

    ``price`` is in dollars (0 to 1). The 1e-9 guards float noise on exact
    cents. Raises ValueError for NaN, a negative count or a price outside
    [0, 1], so a bad input cannot produce a negative fee.
    """
    if any(isinstance(x, bool) or not math.isfinite(x) for x in (count, price, rate)) or rate < 0:
        raise ValueError("taker_fee: expected finite inputs and a nonnegative rate")
    if count < 0:
        raise ValueError(f"taker_fee: count must be >= 0, got {count}")
    if price < 0 or price > 1:
        raise ValueError(f"taker_fee: price must be in [0, 1], got {price}")
    if count == 0 or price == 0 or price == 1:
        return 0.0
    return math.ceil(rate * count * price * (1 - price) * 100 - 1e-9) / 100


def review_quote(price_cents: int, contracts: int = 1, extra_cents: int = 1) -> dict:
    """Payoff for the side being bought, held to a binary $1 or $0 payout.

    Whole contracts at one price, one estimated general taker fee and a flat
    additional cost per contract. No account, forecast or current quote needed.
    Break-even percentages are rounded UP to hundredths of a point.
    """
    if type(price_cents) is not int or not 1 <= price_cents <= 99:
        raise ValueError("price_cents must be a whole number from 1 to 99")
    if type(contracts) is not int or not 1 <= contracts <= 1_000_000:
        raise ValueError("contracts must be a whole number from 1 to 1,000,000")
    if type(extra_cents) is not int or not 0 <= extra_cents <= 100:
        raise ValueError("extra_cents must be a whole number from 0 to 100")
    fee = round(100 * taker_fee(contracts, price_cents / 100))

    def payoff(extra: int) -> dict:
        cost = contracts * (price_cents + extra) + fee
        return {
            "extra_cents_per_contract": extra,
            "break_even_pct": ((100 * cost + contracts - 1) // contracts) / 100,
            "win_pnl_cents": 100 * contracts - cost,
            "loss_pnl_cents": -cost,
        }

    return {
        "price_cents": price_cents,
        "contracts": contracts,
        "estimated_fee_cents": fee,
        "base": payoff(0),
        "stressed": payoff(extra_cents),
    }
