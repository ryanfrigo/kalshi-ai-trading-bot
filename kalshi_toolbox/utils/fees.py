"""Whole-cent estimate of Kalshi trading fees for planning and replay.

The estimate for one order that takes liquidity is

    fee = round_up_to_cent(rate * contracts * P * (1 - P))

with ``P`` the contract price in dollars and ``rate`` 0.07 for general markets.
We round up once per order. Exchange rounding, partial fills, series rates,
maker fees and credits can change the actual charge. Reconcile account results
from executed fees. See https://kalshi.com/docs/kalshi-fee-schedule.pdf
"""

import math
from decimal import Decimal
from fractions import Fraction

__all__ = [
    "GENERAL_TAKER_RATE",
    "taker_fee",
    "taker_fee_cents",
    "review_quote",
    "affordable_contracts",
]

_TAKER_BPS = 700
GENERAL_TAKER_RATE = _TAKER_BPS / 10_000
_SCALE = 1_000_000  # basis points times cents per dollar


def _scaled_fee(price_cents: int) -> int:
    return _TAKER_BPS * price_cents * (100 - price_cents)


def taker_fee_cents(count: int, price_cents: int) -> int:
    """General whole-order fee for whole contracts at a whole-cent price."""
    if type(count) is not int or count < 0:
        raise ValueError("Expected a nonnegative whole count")
    if type(price_cents) is not int or not 0 <= price_cents <= 100:
        raise ValueError("Expected a whole-cent price in [0, 100]")
    return (count * _scaled_fee(price_cents) + _SCALE - 1) // _SCALE


def affordable_contracts(cash_cents: int, price_cents: int) -> int:
    """Most whole contracts covered by cash including a one-fill taker reserve.

    For integer cash and principal, principal + ceil(fee) <= cash exactly
    when principal + fee <= cash. Use integer units for the latter inequality.
    """
    if type(price_cents) is not int or not 1 <= price_cents <= 99:
        return 0
    if type(cash_cents) is not int or cash_cents <= 0:
        return 0
    return cash_cents * _SCALE // (price_cents * _SCALE + _scaled_fee(price_cents))


def _fraction(value: int | float | Decimal) -> Fraction:
    if type(value) is int:
        return Fraction(value)
    if type(value) is float and math.isfinite(value):
        return Fraction(str(value))
    if isinstance(value, Decimal) and value.is_finite():
        # Bound the exponent before expanding an arbitrary power of ten.
        if value.is_zero():
            return Fraction(0)
        if 0 < abs(float(value)) < math.inf:
            return Fraction(value)
    raise ValueError("taker_fee: expected finite numbers")


def taker_fee(
    count: float | Decimal, price: float | Decimal, rate: float | Decimal = GENERAL_TAKER_RATE
) -> float:
    """Estimated fee in dollars for an order of ``count`` contracts at ``price``.

    ``price`` is in dollars (0 to 1). Interpret floats by their decimal text,
    then take one exact ceiling in cents. A positive fraction of a cent
    always counts, including on fractional orders and custom rates.
    """
    n, p, r = map(_fraction, (count, price, rate))
    if n < 0 or r < 0 or not 0 <= p <= 1:
        raise ValueError("taker_fee: expected nonnegative count and rate and a price in [0, 1]")
    cents = math.ceil(r * n * p * (1 - p) * 100)
    try:
        dollars = cents / 100
    except OverflowError:
        raise ValueError("taker_fee: fee exceeds supported precision") from None
    if Fraction(str(dollars)) * 100 != cents:
        raise ValueError("taker_fee: fee exceeds supported precision")
    return dollars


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
    fee = taker_fee_cents(contracts, price_cents)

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
