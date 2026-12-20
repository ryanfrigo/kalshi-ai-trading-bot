"""Read a local paper ledger once. Only numeric values and fixed labels reach HTML."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Context, Decimal, localcontext, ROUND_HALF_EVEN
from itertools import groupby

from kalshi_toolbox.workbench import Rule, demo, fee, replay

_SCALE = 10000


@dataclass(frozen=True)
class SignalRow:
    number: int
    entered: datetime
    posted: datetime | None
    side: str
    entry: int
    result: str
    gross: int | None
    charge: int | None


@dataclass(frozen=True)
class Summary:
    rows: list[SignalRow]
    gross: list[int]
    estimate: list[int] | None


def _time(value) -> datetime:
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("Missing timezone")
    return stamp.astimezone(timezone.utc)


def _number(value, lower=0, upper=1) -> Decimal:
    if type(value) not in (int, float) or not lower <= value <= upper:
        raise ValueError("Invalid amount")
    return Decimal(str(value))


def _scaled(value: Decimal) -> int:
    return int((value * _SCALE).to_integral_value(rounding=ROUND_HALF_EVEN))


def settlement_gross(side: str, entry_price: float, settlement_price: float) -> int:
    """Dollars in ten-thousandths, shared by the writer and the read-only check."""
    if side not in ("YES", "NO"):
        raise ValueError("Unexpected side")
    with localcontext(Context(prec=36)):
        payout = _number(settlement_price)
        if side == "NO":
            payout = 1 - payout
        return _scaled(payout - _number(entry_price))


def _signal(item: dict) -> SignalRow:
    number = item["id"]
    side = item["side"]
    if type(number) is not int or not 0 < number < 2**63 or side not in ("YES", "NO"):
        raise ValueError("Invalid signal")
    entry = _number(item["entry_price"])
    if not 0 < entry < 1 or not 0 < _scaled(entry) < _SCALE:
        raise ValueError("Invalid signal price")
    entered = _time(item["timestamp"])
    result = item["outcome"]
    posted, value, profit = item["settled_at"], item["settlement_price"], item["pnl"]
    if result == "pending":
        if posted is not None or value is not None or profit is not None:
            raise ValueError("Pending row with a result")
        return SignalRow(number, entered, None, side, _scaled(entry), result, None, None)
    posted = _time(posted)
    if posted < entered:
        raise ValueError("Result predates the signal")
    pnl = _number(profit, lower=-1)
    gross = _scaled(pnl)
    if gross != _SCALE * pnl:
        raise ValueError("Unexpected result precision")
    if result == "void":
        if value is not None or gross:
            raise ValueError("Inconsistent refund")
        charge = 0
    else:
        label = "win" if gross > 0 else "loss" if gross < 0 else "push"
        if result != label or gross != settlement_gross(side, item["entry_price"], value):
            raise ValueError("Inconsistent result")
        cents = entry * 100
        charge = fee(1, int(cents)) * 100 if cents == int(cents) else None
    return SignalRow(number, entered, posted, side, _scaled(entry), result, gross, charge)


def summarize(signals: list[dict]) -> Summary:
    """Recompute gross per contract in 1/10000 dollars. Combine simultaneous postings."""
    with localcontext(Context(prec=36)):
        rows = [_signal(item) for item in signals]
    if len({r.number for r in rows}) != len(rows):
        raise ValueError("Duplicate signal")
    posted = sorted((r for r in rows if r.posted), key=lambda r: r.posted)
    gross = [0]
    estimate = [0] if all(r.charge is not None for r in posted) else None
    for _, group in groupby(posted, key=lambda r: r.posted):
        block = list(group)
        gain = sum(r.gross for r in block)
        gross.append(gross[-1] + gain)
        if estimate is not None:
            estimate.append(estimate[-1] + gain - sum(r.charge for r in block))
    return Summary(sorted(rows, key=lambda r: (r.entered, r.number), reverse=True), gross, estimate)


def metrics(view: Summary) -> dict:
    """Compute aggregate dollars from verified settlements only.

    The older total_pnl key keeps its two-place gross convention. The exact
    four-place gross and estimated totals are absent without usable evidence.
    """
    posted = [r for r in view.rows if r.posted is not None]
    settled = len(posted)
    wins = sum(r.result == "win" for r in posted)
    losses = sum(r.result == "loss" for r in posted)
    gross = view.gross[-1]
    estimate = view.estimate[-1] if settled and view.estimate is not None else None
    fees = gross - estimate if estimate is not None else None
    drawdown = None
    if estimate is not None:
        high = drawdown = 0
        for point in view.estimate:
            high = max(high, point)
            drawdown = max(drawdown, high - point)
    return {
        "total_signals": len(view.rows), "settled": settled, "pending": len(view.rows) - settled,
        "wins": wins, "losses": losses, "voids": sum(r.result == "void" for r in posted),
        "pushes": sum(r.result == "push" for r in posted),
        "win_rate": round(wins / (wins + losses) * 100, 1) if wins + losses else 0.0,
        "total_pnl": round(gross / _SCALE, 2),
        "avg_return": round(gross / settled) / _SCALE if settled else 0.0,
        "best_trade": max((r.gross for r in posted), default=0) / _SCALE,
        "worst_trade": min((r.gross for r in posted), default=0) / _SCALE,
        "gross_pnl": gross / _SCALE if settled else None,
        "estimated_entry_fees": fees / _SCALE if fees is not None else None,
        "estimated_net_pnl": estimate / _SCALE if estimate is not None else None,
        "estimated_drawdown": drawdown / _SCALE if drawdown is not None else None,
    }


def example() -> list[dict]:
    """Reproduce the builder's forecast rule on sample five, one unit per filled market."""
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = []
    for trade in replay(demo(5), Rule("forecast", size=1)):
        if not trade.filled:
            continue
        when = start + timedelta(hours=trade.market)
        gross = trade.net + trade.fee
        rows.append({
            "id": trade.market, "timestamp": when.isoformat(),
            "settled_at": (when + timedelta(minutes=30)).isoformat(),
            "side": trade.side.upper(), "entry_price": trade.price / 100,
            "settlement_price": int(trade.yes), "pnl": gross / 100,
            "outcome": "win" if gross > 0 else "loss",
        })
    return rows
