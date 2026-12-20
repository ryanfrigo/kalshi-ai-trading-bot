"""Per-order buy fees for offline estimates. Call within a local 64-digit context.

https://docs.kalshi.com/getting_started/fee_rounding
https://kalshi.com/docs/kalshi-fee-schedule.pdf
"""

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from kalshi_toolbox.utils.fees import GENERAL_TAKER_RATE

_MICRO = Decimal("0.000001")
_TAKER = Decimal(str(GENERAL_TAKER_RATE))
_MAKER = Decimal("0.0175")
_ZERO = Decimal(0)


def valid_buy_price(price: Decimal) -> bool:
    """The fixed-point price lies inside the payout and uses at most four places."""
    exponent = price.as_tuple().exponent
    return isinstance(exponent, int) and exponent >= -4 and 0 < price < 1


def trade_fee(contracts: Decimal, price: Decimal, multiplier: Decimal, *, maker: bool) -> Decimal:
    """For one validated fill. The multiplier is explicit even for free makers."""
    rate = _MAKER if maker else _TAKER
    return (rate * multiplier * contracts * price * (1 - price)).quantize(
        _MICRO, rounding=ROUND_CEILING
    )


@dataclass
class BuyFees:
    """One separate fee accumulator for each modeled balance precision."""

    quantum: Decimal
    trade: Decimal = _ZERO
    rounding: Decimal = _ZERO
    rebate: Decimal = _ZERO

    def add_buy(self, cost: Decimal, fee: Decimal) -> None:
        # A negative cash change is floored. Equivalently round the debit up.
        debit = cost + fee
        extra = debit.quantize(self.quantum, rounding=ROUND_CEILING) - debit
        self.trade += fee
        self.rounding += extra
        available = self.rounding - self.rebate
        # Refund whole grid increments only, capped by this fill's total fee.
        self.rebate += min(available, fee + extra).quantize(self.quantum, rounding=ROUND_FLOOR)

    def summary(self, cost: Decimal, filled: Decimal) -> dict:
        net = self.trade + self.rounding - self.rebate
        cash = cost + net
        break_even = (
            (100 * cash / filled).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
            if filled
            else None
        )
        return {
            "trade_fee_dollars": f"{self.trade:.6f}",
            "rounding_dollars": f"{self.rounding:.6f}",
            "rebate_dollars": f"{self.rebate:.6f}",
            "carry_dollars": f"{self.rounding - self.rebate:.6f}",
            "fee_dollars": f"{net:.6f}",
            "cash_dollars": f"{cash:.6f}",
            "win_dollars": f"{filled - cash:.6f}",
            "loss_dollars": f"{-cash:.6f}",
            "break_even_pct": str(break_even) if filled else None,
        }

    def comparison(self, cost: Decimal, filled: Decimal) -> dict:
        """Hold every fill constant and reset rounding carry at each order boundary."""
        # On a brand-new order the first fill adds strictly less than one
        # balance increment of carry, so it cannot receive a rebate.
        separate = BuyFees(self.quantum, trade=self.trade, rounding=self.rounding).summary(
            cost, filled
        )
        # Rounding on unrelated orders never forms a shared carry balance.
        del separate["carry_dollars"]
        return {
            "one_order": self.summary(cost, filled),
            "separate_orders": separate,
            "extra_cost_dollars": f"{self.rebate:.6f}",
        }


def fee_ledgers() -> dict[str, BuyFees]:
    return {"direct": BuyFees(Decimal("0.0001")), "non_direct": BuyFees(Decimal("0.01"))}
