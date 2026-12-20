"""Verify one local paper snapshot before displaying any performance.

Internal consistency cannot establish that a signal existed at the time, that a
fill was available or that the supplied ledger covers all decisions.
"""

import math
from datetime import datetime, timezone
from fractions import Fraction

from kalshi_toolbox.paper import tracker
from kalshi_toolbox.utils.execution_time import execution_time
from kalshi_toolbox.utils.fees import taker_fee


class PaperReportError(ValueError):
    """A fixed, non-identifying explanation that is safe to display."""


def _amount(value: object) -> Fraction:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError
    return Fraction(str(value))


def _check_result(row: dict, price: Fraction) -> None:
    if row["outcome"] == "void":
        if row["settlement_price"] is not None:
            raise ValueError
        gross = fee = Fraction(0)
    else:
        yes = _amount(row["settlement_price"])
        if not 0 <= yes <= 1:
            raise ValueError
        gain = (yes if row["side"] == "YES" else 1 - yes) - price
        outcome = "win" if gain > 0 else "loss" if gain < 0 else "push"
        if row["outcome"] != outcome:
            raise ValueError
        # The ledger records the sign before rounding gross P&L to four places.
        gross = round(gain, 4)
        fee = _amount(taker_fee(1, row["entry_price"]))
    if (
        _amount(row["pnl"]) != gross
        or _amount(row["estimated_fee"]) != fee
        or _amount(row["estimated_net_pnl"]) != gross - fee
    ):
        raise ValueError


def _check_row(row: dict, now: datetime) -> None:
    entered = execution_time(row["timestamp"])
    price = _amount(row["entry_price"])
    if (
        type(row["id"]) is not int
        or row["id"] <= 0
        or not isinstance(row["market_id"], str)
        or not row["market_id"].strip()
        or not isinstance(row["market_title"], str)
        or any(
            row[k] is not None and not isinstance(row[k], str) for k in ("reasoning", "strategy")
        )
        or row["side"] not in ("YES", "NO")
        or not 0 < price < 1
        or (row["confidence"] is not None and not 0 <= _amount(row["confidence"]) <= 1)
        or entered > now
    ):
        raise ValueError
    if row["outcome"] == "pending":
        tracker.check_pending(row)
        if row["estimated_net_pnl"] is not None or row["estimated_fee"] is not None:
            raise ValueError
    else:
        settled = execution_time(row["settled_at"])
        if not entered < settled <= now:
            raise ValueError
        _check_result(row, price)


def read_report() -> tuple[list[dict], dict]:
    """Read once. Withhold partial totals and normalize event order to UTC."""
    rows = tracker.get_all_signals()
    return review_rows(rows, datetime.now(timezone.utc))


def review_rows(rows: list[dict], now: datetime) -> tuple[list[dict], dict]:
    """Apply the same checks to actual local records and the fictional example."""
    try:
        seen = set()
        for row in rows:
            _check_row(row, now)
            if row["id"] in seen:
                raise ValueError
            seen.add(row["id"])
        rows = sorted(
            rows, key=lambda row: (execution_time(row["timestamp"]), row["id"]), reverse=True
        )
        stats = tracker.summarize_signals(rows)
        # Preserve subcent amounts, including a loss smaller than one cent.
        settled = [row for row in rows if row["outcome"] != "pending"]
        amounts = [_amount(row["pnl"]) for row in settled]
        total = sum(amounts, Fraction(0))
        fees = sum((_amount(row["estimated_fee"]) for row in settled), Fraction(0))
        stats["total_pnl"] = float(total)
        stats["estimated_fees"] = float(fees)
        stats["estimated_net_pnl"] = float(total - fees)
        if amounts:
            stats["avg_return"] = float(round(total / len(amounts), 4))
        stats["voids"] = sum(row["outcome"] == "void" for row in settled)
        stats["pushes"] = sum(row["outcome"] == "push" for row in settled)
        stats["profitable"] = sum(row["estimated_net_pnl"] > 0 for row in settled)

        # Two hypothetical binary endpoints. Round each entry just as the
        # ledger would at settlement. Neither case books a pending return.
        low = high = total - fees
        for row in rows:
            if row["outcome"] == "pending":
                price = _amount(row["entry_price"])
                fee = _amount(taker_fee(1, row["entry_price"]))
                low += round(-price, 4) - fee
                high += round(1 - price, 4) - fee
        stats.update(if_pending_lose=float(low), if_pending_win=float(high))
        return rows, stats
    except (KeyError, ValueError, TypeError, ArithmeticError, OSError):
        raise PaperReportError(
            "Paper summary withheld. Check the private ledger for conflicting entries, "
            "times or payouts. Any earlier dashboard is unchanged."
        ) from None


def dollars(value, digits=2):
    """Use four places for a nonzero fraction of a cent."""
    if value is None:
        return "—"
    if round(value, 2) != value:
        digits = 4
    return ("−" if value < 0 else "") + f"${abs(value):,.{digits}f}"
