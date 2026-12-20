"""Reproducible paper trades on fictional binary contracts. Python 3.12+, no packages.

Run this file to see totals or pass --csv for a ledger in integer cents. Change
RULE and SAMPLE below, then try another run. No network, accounts or live orders.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import sys
from typing import Iterable, Iterator, NamedTuple


def _integer(value: int, low: int, high: int, name: str) -> None:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}")


@dataclass(frozen=True)
class Rule:
    """Prices, required edge per contract and per-forecast cost are in cents."""

    method: str
    limit: int = 60
    size: int = 5
    min_edge: int = 2
    cost: int = 0
    move: int = 0

    def __post_init__(self):
        if self.method not in ("yes", "no", "forecast"):
            raise ValueError("Unknown rule. Use yes, no or forecast.")
        _integer(self.limit, 1, 99, "limit")
        _integer(self.size, 1, 20, "size")
        _integer(self.min_edge, 1, 20, "min_edge")
        _integer(self.cost, 0, 100, "cost")
        _integer(self.move, 0, 10, "move")


# Edit these two lines to change the experiment.
RULE = Rule("yes", limit=60, size=5, min_edge=2, cost=0, move=0)
SAMPLE = 1


@dataclass(frozen=True)
class Quote:
    """One top-of-book snapshot. Depth is available whole contracts on the ask."""

    yes_ask: int
    no_ask: int
    yes_depth: int
    no_depth: int

    def __post_init__(self):
        for ask in (self.yes_ask, self.no_ask):
            _integer(ask, 1, 99, "ask")
        if self.yes_ask + self.no_ask < 100:
            raise ValueError("Crossed book")
        for depth in (self.yes_depth, self.no_depth):
            _integer(depth, 0, 10**9, "depth")


class Decision(NamedTuple):
    side: str
    ask: int
    depth: int
    price: int
    filled: int
    fee: int
    cost: int
    reason: str


def fee(size: int, price: int) -> int:
    """Example taker fee rounded up once per fill. Real schedules can differ."""
    _integer(size, 1, 20, "size")
    _integer(price, 1, 99, "price")
    return (7 * size * price * (100 - price) + 9999) // 10000


def decide(book: Quote, rule: Rule, forecast: int | None = None) -> Decision:
    """Evaluate one quote without a result. A forecast is a whole YES percentage.

    A rule may buy one side at the displayed depth, or pass. Forecast cost applies
    to every request, including a missing answer. It is sunk when choosing a side.
    """
    side, cost, win = rule.method, 0, 0
    if rule.method == "forecast":
        cost = rule.cost
        if forecast is None:
            return Decision("", 0, 0, 0, 0, 0, cost, "missing")
        _integer(forecast, 0, 100, "forecast")
        side = "yes" if forecast - book.yes_ask >= 100 - forecast - book.no_ask else "no"
        win = forecast if side == "yes" else 100 - forecast
    ask, depth = (book.yes_ask, book.yes_depth) if side == "yes" else (book.no_ask, book.no_depth)
    price = ask + rule.move
    size = min(rule.size, depth)
    if price > rule.limit:
        return Decision(side, ask, depth, price, 0, 0, cost, "limit")
    if not size:
        return Decision(side, ask, depth, price, 0, 0, cost, "empty")
    charge = fee(size, price)
    if rule.method == "forecast" and (win - price - rule.min_edge) * size < charge:
        return Decision(side, ask, depth, price, 0, 0, cost, "edge")
    reason = "partial" if size < rule.size else "filled"
    return Decision(side, ask, depth, price, size, charge, cost, reason)


class Row(NamedTuple):
    market: int
    forecast: int | None
    side: str
    ask: int
    depth: int
    price: int
    filled: int
    fee: int
    cost: int
    reason: str
    yes: bool
    net: int
    total: int
    drawdown: int


Trial = tuple[Quote, int | None, bool]


def replay(trials: Iterable[Trial], rule: Rule = RULE) -> Iterator[Row]:
    """One independent market at a time, held to settlement before the next."""
    total = peak = 0
    for i, (quote, forecast, yes) in enumerate(trials, 1):
        if rule.method != "forecast":
            forecast = None
        order = decide(quote, rule, forecast)
        if type(yes) is not bool:
            raise ValueError("A binary YES or NO settlement is required")
        payout = 100 if (order.side == "yes") == yes else 0
        net = (payout - order.price) * order.filled - order.fee - order.cost
        total += net
        peak = max(peak, total)
        yield Row(i, forecast, *order, yes, net, total, peak - total)


def demo(sample: int = SAMPLE) -> Iterator[Trial]:
    """48 made-up quotes. Forecasts are noisy midpoints with no hidden advantage."""
    _integer(sample, 1, 6, "sample")
    state = sample

    def draw(n: int) -> int:
        nonlocal state
        state = (48271 * state) % 2147483647
        return state % n

    for _ in range(48):
        mid = 15 + draw(71)
        half = 1 + draw(3)
        book = Quote(mid + half, 100 - mid + half, draw(11), draw(11))
        forecast = mid + draw(29) - 14
        yield book, forecast, draw(100) < mid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="store_true", help="print every decision in cents")
    parser.add_argument("--sample", type=int, choices=range(1, 7), default=SAMPLE)
    args = parser.parse_args()
    rows = list(replay(demo(args.sample)))
    if args.csv:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(Row._fields)
        writer.writerows(rows)
        return
    print(f"Fictional sample {args.sample} · {RULE}")
    print(f"Traded {sum(r.filled > 0 for r in rows)} of {len(rows)} markets")
    print(f"Fees {sum(r.fee for r in rows)}¢ · forecasts {sum(r.cost for r in rows)}¢")
    net = rows[-1].total
    drawdown = max(r.drawdown for r in rows)
    print(f"Net {'-' if net < 0 else ''}${abs(net) / 100:.2f} · largest drawdown ${drawdown / 100:.2f}")


if __name__ == "__main__":
    main()
