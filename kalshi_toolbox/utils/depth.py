"""Illustrate a bounded binary buy from a single book, one taker fill per level.

The input is already local. There is no strategy, credential or order client.
https://docs.kalshi.com/getting_started/fee_rounding
https://kalshi.com/docs/kalshi-fee-schedule.pdf
"""

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal, localcontext
from typing import Literal

from kalshi_toolbox.utils.balances import fixed_amount, fixed_count
from kalshi_toolbox.utils.fees import GENERAL_TAKER_RATE
from kalshi_toolbox.utils.orderbook import read_book

_MICRO = Decimal("0.000001")
_RATE = Decimal(str(GENERAL_TAKER_RATE))
_ZERO = Decimal(0)


def demo_book() -> dict:
    """Small invented ladder with a fractional top level and sub-cent prices."""
    return {
        "orderbook_fp": {
            "yes_dollars": [
                ["0.3175", "7.50"],
                ["0.3450", "2.00"],
                ["0.3600", "1.25"],
                ["0.3850", "3.25"],
            ],
            "no_dollars": [
                ["0.5125", "9.50"],
                ["0.5500", "5.00"],
                ["0.5710", "3.25"],
                ["0.5825", "2.00"],
                ["0.5985", "1.25"],
            ],
        }
    }


@dataclass
class _Fees:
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


def review_depth(
    snapshot: dict,
    *,
    side: Literal["yes", "no"],
    contracts: str,
    limit: str,
    multiplier: str = "1",
    ticker: str | None = None,
) -> dict:
    """Walk implied asks, compare fee precision and retain unfilled contracts.

    Inputs use fixed-point strings. This assumes a new order and no prior
    rounding carry. Displayed quantities can change or split across many fills.
    All financial output uses decimal strings so JSON round trips preserve it.
    """
    book = read_book(snapshot, ticker=ticker)
    units, cap, factor = fixed_count(contracts), fixed_amount(limit), fixed_amount(multiplier)
    if not units or not 0 < cap < 1 or cap.as_tuple().exponent < -4:
        raise ValueError("Invalid order size or limit")
    with localcontext(Context(prec=64)):
        ledgers = {"direct": _Fees(Decimal("0.0001")), "non_direct": _Fees(Decimal("0.01"))}
        levels = []
        remaining = units
        cost = _ZERO
        best = None
        stop = "empty"
        for ask, size in book.asks(side):
            if best is None:
                best = ask
            taken = min(size, remaining) if ask <= cap else _ZERO
            if taken:
                principal = ask * taken
                charge = (_RATE * factor * taken * ask * (1 - ask)).quantize(
                    _MICRO, rounding=ROUND_CEILING
                )
                for ledger in ledgers.values():
                    ledger.add_buy(principal, charge)
                cost += principal
                remaining -= taken
            stop = "complete" if not remaining else "limit" if ask > cap else "depth"
            levels.append(
                {
                    "ask_dollars": f"{ask:.4f}",
                    "visible": f"{size:.2f}",
                    "taken": f"{taken:.2f}",
                    "above_limit": ask > cap,
                }
            )
        filled = units - remaining
        return {
            "schema": 1,
            "side": side,
            "contracts": f"{units:.2f}",
            "limit_dollars": f"{cap:.4f}",
            "multiplier": format(factor, "f"),
            "filled": f"{filled:.2f}",
            "remaining": f"{remaining:.2f}",
            "stop": stop,
            "best_ask_dollars": f"{best:.4f}" if best is not None else None,
            "average_dollars": f"{cost/filled:.6f}" if filled else None,
            "notional_dollars": f"{cost:.6f}",
            "price_impact_dollars": f"{cost - (best or _ZERO) * filled:.6f}",
            "precision": {name: ledger.summary(cost, filled) for name, ledger in ledgers.items()},
            "levels": levels,
        }
