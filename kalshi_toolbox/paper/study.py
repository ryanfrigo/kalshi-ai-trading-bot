"""Bounded paper execution on chronological, independently supplied snapshots.

This module never imports an authenticated client. The same order decision used
by the browser download runs on each quote. A fill reserves simulated cash and
event exposure until the corresponding settlement becomes observable.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import groupby
import re
from typing import Iterable

from kalshi_toolbox.paper.books import Top
from kalshi_toolbox.workbench import Decision, Rule, decide, demo


def validate_ticker(ticker: str) -> None:
    if not isinstance(ticker, str) or not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{0,127}", ticker):
        raise ValueError("Invalid ticker")


def _identity(ticker: str, at: datetime) -> None:
    validate_ticker(ticker)
    if not isinstance(at, datetime) or at.utcoffset() is None:
        raise ValueError("Expected a timezone-aware timestamp")


@dataclass(frozen=True)
class Snapshot:
    ticker: str
    event: str
    at: datetime
    close: datetime
    book: Top | None

    def __post_init__(self):
        _identity(self.ticker, self.at)
        _identity(self.event, self.close)
        if self.close <= self.at:
            raise ValueError("Market already closed")
        if self.book is not None and not isinstance(self.book, Top):
            raise ValueError("Expected a checked order book")


@dataclass(frozen=True)
class Forecast:
    ticker: str
    at: datetime
    yes_pct: int

    def __post_init__(self):
        _identity(self.ticker, self.at)
        if type(self.yes_pct) is not int or not 0 <= self.yes_pct <= 100:
            raise ValueError("Expected a whole YES percentage between 0 and 100")


@dataclass(frozen=True)
class Outcome:
    ticker: str
    at: datetime
    yes: bool

    def __post_init__(self):
        _identity(self.ticker, self.at)
        if type(self.yes) is not bool:
            raise ValueError("Expected a binary settlement")


@dataclass(frozen=True)
class Limits:
    """Paper-only starting cash, per-fill and per-event caps in cents."""

    cash: int = 100_000
    per_order: int = 2_500
    per_event: int = 5_000
    forecast_age: int = 300

    def __post_init__(self):
        for amount in (self.cash, self.per_order, self.per_event):
            if type(amount) is not int or not 1 <= amount <= 10**12:
                raise ValueError("Paper limits must be positive integer cents")
        if type(self.forecast_age) is not int or not 0 <= self.forecast_age <= 86400:
            raise ValueError("Invalid age in seconds")


@dataclass(frozen=True)
class Report:
    summary: dict
    rows: list[dict]
    # Internal contributions for matched comparisons. Never include IDs in the summary.
    _by_event: dict[str, int] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class _Position:
    event: str
    decision: Decision
    basis: int


def _validate(books: list[Snapshot], forecasts: list[Forecast], outcomes: list[Outcome]):
    if not books:
        raise ValueError("No snapshots")
    last: dict[str, Snapshot] = {}
    previous = None
    for item in books:
        if previous is not None and item.at < previous:
            raise ValueError("Snapshots must be in chronological order")
        old = last.get(item.ticker)
        if old and (old.at == item.at or old.event != item.event):
            raise ValueError("Duplicate snapshot or inconsistent event")
        previous = item.at
        last[item.ticker] = item
    if len({(p.ticker, p.at) for p in forecasts}) != len(forecasts):
        raise ValueError("Duplicate forecast")
    if len({p.ticker for p in outcomes}) != len(outcomes):
        raise ValueError("Duplicate outcome")
    if any(p.ticker not in last for p in forecasts + outcomes):
        raise ValueError("Unmatched forecast or outcome")
    if any(p.at <= last[p.ticker].at for p in outcomes):
        raise ValueError("A snapshot is at or after settlement")


class _Ledger:
    def __init__(self, limits: Limits):
        self.limits = limits
        self.cash = self.minimum = limits.cash
        self.realized = self.high = self.drawdown = self.fees = self.cost = 0
        self.positions: dict[str, _Position] = {}
        self.reserved: Counter[str] = Counter()
        self.by_event: Counter[str] = Counter()
        self.events: set[str] = set()

    def _record(self):
        self.minimum = min(self.minimum, self.cash)
        current = self.realized - self.cost
        self.high = max(self.high, current)
        self.drawdown = max(self.drawdown, self.high - current)

    def settle(self, group: Iterable[Outcome]):
        # One timestamp is one observation. File order must not change drawdown.
        for outcome in group:
            self._credit(outcome)
        self._record()

    def _credit(self, outcome: Outcome):
        position = self.positions.pop(outcome.ticker, None)
        if position is None:
            return
        fill = position.decision
        wins = (fill.side == "yes") == outcome.yes
        proceeds = 100 * fill.filled if wins else 0
        self.cash += proceeds
        self.reserved[position.event] -= position.basis
        self.realized += proceeds - position.basis
        self.by_event[position.event] += proceeds - position.basis

    def execute(self, item: Snapshot, order: Decision) -> str:
        """Reserve all-in cost once. Refuse an oversized fill instead of resizing it."""
        self.cash -= order.cost
        self.cost += order.cost
        self.by_event[item.event] -= order.cost
        self._record()
        if order.filled == 0:
            return order.reason
        basis = order.filled * order.price + order.fee
        if basis > self.limits.per_order:
            return "order_cap"
        if self.reserved[item.event] + basis > self.limits.per_event:
            return "event_cap"
        if basis > self.cash:
            return "cash"
        self.positions[item.ticker] = _Position(item.event, order, basis)
        self.events.add(item.event)
        self.reserved[item.event] += basis
        self.cash -= basis
        self.fees += order.fee
        self._record()
        return order.reason


def _scores(scored: dict[str, tuple[int, int]], outcomes: list[Outcome]) -> dict:
    # Score the first usable forecast per market, including skipped entries.
    model = midpoint = n = 0
    for item in outcomes:
        pair = scored.get(item.ticker)
        if pair is None:
            continue
        n += 1
        target = int(item.yes) * 20_000
        model += (pair[0] - target) ** 2
        midpoint += (pair[1] - target) ** 2
    denom = 20_000**2 * n
    return {
        "scored_markets": n,
        "forecast_brier": round(model / denom, 6) if n else None,
        "midpoint_brier": round(midpoint / denom, 6) if n else None,
    }


def _answers(books: list[Snapshot], forecasts: list[Forecast], limits: Limits):
    """Yield the latest eligible percentage and a stale flag at every snapshot."""
    pending = iter(sorted(forecasts, key=lambda f: f.at))
    next_answer = next(pending, None)
    available: dict[str, Forecast] = {}
    age = timedelta(seconds=limits.forecast_age)
    for item in books:
        while next_answer and next_answer.at <= item.at:
            available[next_answer.ticker] = next_answer
            next_answer = next(pending, None)
        answer = available.get(item.ticker)
        stale = bool(answer and item.at - answer.at > age)
        yield (answer.yes_pct if answer and not stale else None), stale


def _midpoint(book: Top) -> int:
    # Keep the midpoint exact at 1/20000 dollar resolution.
    return 10000 + book.yes_ticks - book.no_ticks


def compare_forecasts(
    books: Iterable[Snapshot],
    first: Iterable[Forecast],
    second: Iterable[Forecast],
    outcomes: Iterable[Outcome] = (),
    *,
    limits: Limits = Limits(),
) -> dict:
    """Score the first usable common observation per market, before trading filters.

    A single earlier answer, an unavailable book or predictions that never
    overlap cannot earn either source a place in the matched denominator.
    Settlement determines scoring only after the observation is fixed.
    """
    books, first, second, outcomes = list(books), list(first), list(second), list(outcomes)
    _validate(books, first, outcomes)
    _validate(books, second, outcomes)
    seen_a, seen_b = set(), set()
    events = {}
    scores_a, scores_b = {}, {}
    answers = zip(
        books, _answers(books, first, limits), _answers(books, second, limits), strict=True
    )
    for item, (a, _), (b, _) in answers:
        key = item.ticker
        if item.book is None or key in events:
            continue
        if a is not None:
            seen_a.add(key)
        if b is not None:
            seen_b.add(key)
        if a is not None and b is not None:
            events[key] = item.event
            midpoint = _midpoint(item.book)
            scores_a[key] = (a * 200, midpoint)
            scores_b[key] = (b * 200, midpoint)
    left = _scores(scores_a, outcomes)
    right = _scores(scores_b, outcomes)
    return {
        "matched_markets": len(events),
        "scored_markets": left["scored_markets"],
        "scored_events": len({events[o.ticker] for o in outcomes if o.ticker in events}),
        "a_only": len(seen_a - seen_b),
        "b_only": len(seen_b - seen_a),
        "different_times": len(seen_a & seen_b) - len(events),
        "neither": len({s.ticker for s in books} - seen_a - seen_b),
        "a_brier": left["forecast_brier"],
        "b_brier": right["forecast_brier"],
        "midpoint_brier": left["midpoint_brier"],
    }


def evaluate(
    books: Iterable[Snapshot],
    forecasts: Iterable[Forecast] = (),
    outcomes: Iterable[Outcome] = (),
    *,
    rule: Rule,
    limits: Limits = Limits(),
) -> Report:
    """Compare future outcomes only after decisions, using the given paper limits.

    The latest forecast available by capture time is eligible, up to the age
    limit. The request fee is incurred once per evaluated forecast snapshot,
    even if the answer is missing, stale or later rejected by a cap.
    """
    books = list(books)
    forecasts = list(forecasts)
    outcomes = sorted(outcomes, key=lambda p: p.at)
    _validate(books, forecasts, outcomes)
    ledger = _Ledger(limits)
    scores: dict[str, tuple[int, int]] = {}
    answers = _answers(books, forecasts if rule.method == "forecast" else [], limits)
    settlements = [(at, list(group)) for at, group in groupby(outcomes, key=lambda p: p.at)]
    o = 0
    rows = []
    for item, (pct, stale) in zip(books, answers, strict=True):
        while o < len(settlements) and settlements[o][0] <= item.at:
            ledger.settle(settlements[o][1])
            o += 1
        order = None
        prior_cost = ledger.cost
        if item.ticker in ledger.positions:
            reason = "already_held"
        elif item.book is None:
            reason = "unavailable"
        elif rule.method == "forecast" and rule.cost > ledger.cash:
            reason = "forecast_budget"
        else:
            book = item.book
            if pct is not None:
                scores.setdefault(item.ticker, (pct * 200, _midpoint(book)))
            order = decide(book.quote, rule, pct)
            reason = ledger.execute(item, order)
            if stale and reason == "missing":
                reason = "stale"
        filled = order is not None and reason in ("filled", "partial")
        rows.append(
            {
                "ticker": item.ticker,
                "event": item.event,
                "at": item.at.isoformat(),
                "forecast_pct": pct if order else None,
                "reason": reason,
                "side": order.side if order and order.side else None,
                "price_cents": order.price if order and order.side else None,
                "filled": order.filled if filled else 0,
                "fee_cents": order.fee if filled else 0,
                "forecast_cost_cents": ledger.cost - prior_cost,
                "cash_cents": ledger.cash,
            }
        )
    for _, group in settlements[o:]:
        ledger.settle(group)
    reasons = Counter(r["reason"] for r in rows)
    realized = ledger.realized - ledger.cost
    net = None if ledger.positions else realized
    best = max([0, *ledger.by_event.values()])
    return Report(
        {
            "mode": "paper",
            "snapshots": len(rows),
            "adjusted_books": sum(bool(s.book and s.book.adjusted) for s in books),
            "events": len({s.event for s in books}),
            "traded_events": len(ledger.events),
            "trades": reasons["filled"] + reasons["partial"],
            "reasons": dict(reasons),
            "fees_cents": ledger.fees,
            "forecast_cost_cents": ledger.cost,
            "closed_pnl_cents": ledger.realized,
            "open_positions": len(ledger.positions),
            "open_at_cost_cents": sum(ledger.reserved.values()),
            "ending_cash_cents": ledger.cash,
            "min_cash_cents": ledger.minimum,
            "realized_drawdown_cents": ledger.drawdown,
            "net_cents": net,
            "without_best_event_cents": net - best if net is not None else None,
            **_scores(scores, outcomes),
        },
        rows,
        dict(ledger.by_event),
    )


def synthetic(sample: int) -> tuple[list[Snapshot], list[Forecast], list[Outcome]]:
    """The same 48 sequential contracts as the standalone Python download."""
    books, forecasts, outcomes = [], [], []
    start = datetime(2030, 1, 1, tzinfo=timezone.utc)
    for i, (book, forecast, yes) in enumerate(demo(sample), 1):
        ticker = f"SIM-{i:02d}"
        at = start + timedelta(hours=i)
        top = Top(book.yes_ask * 100, book.no_ask * 100, book.yes_depth * 100, book.no_depth * 100)
        books.append(Snapshot(ticker, ticker, at, at + timedelta(minutes=30), top))
        forecasts.append(Forecast(ticker, at, forecast))
        outcomes.append(Outcome(ticker, at + timedelta(minutes=32), yes))
    return books, forecasts, outcomes
