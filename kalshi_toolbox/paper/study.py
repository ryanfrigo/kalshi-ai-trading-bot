"""Bounded paper execution on chronological, independently supplied snapshots.

This module never imports an authenticated client. The same order decision used
by the browser download runs on each quote. A fill reserves simulated cash and
event exposure until the corresponding settlement becomes observable.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from itertools import chain, groupby
from typing import Iterable

from kalshi_toolbox.paper.books import BOOK_ISSUES, Top
from kalshi_toolbox.paper.forecasts import Forecast, Request, RequestLog, collect, identity
from kalshi_toolbox.paper.forecasts import validate_ticker as validate_ticker
from kalshi_toolbox.paper.strategy import Plan, Strategy, prepare
from kalshi_toolbox.workbench import Decision, Rule, decide, demo


MICROS_PER_CENT = 10_000


def _round_up(micros: int) -> int:
    return (micros + MICROS_PER_CENT - 1) // MICROS_PER_CENT


@dataclass(frozen=True)
class Snapshot:
    ticker: str
    event: str
    at: datetime
    close: datetime
    book: Top | None
    book_issue: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        identity(self.ticker, self.at)
        identity(self.event, self.close)
        if self.close <= self.at:
            raise ValueError("Market already closed")
        if self.book is not None and not isinstance(self.book, Top):
            raise ValueError("Expected a checked order book")
        if self.book_issue is not None and (
            self.book is not None or type(self.book_issue) is not str or self.book_issue not in BOOK_ISSUES
        ):
            raise ValueError("Invalid reason for a missing book")


@dataclass(frozen=True)
class Outcome:
    ticker: str
    at: datetime
    yes: bool

    def __post_init__(self):
        identity(self.ticker, self.at)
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
    # Event contributions in millionths of a dollar, excluded from public summaries.
    _by_event: dict[str, int] = field(default_factory=dict, repr=False)


def differences(left: Report, right: Report, *, stress: bool = False) -> dict:
    """Compare published cents and, when available, exact sub-cent charges."""
    a, b = left.summary["net_cents"], right.summary["net_cents"]
    settled = a is not None and b is not None
    delta = a - b if settled else None
    result = {"net_difference_cents": delta}
    first, second = left._by_event, right._by_event
    x, y = sum(first.values()), sum(second.values())
    if "billing" in left.summary or "billing" in right.summary:
        result["net_difference_microusd"] = x - y if settled else None
    if stress:
        # Drop the same event on both sides and round each remaining ledger
        # independently. Removing a sub-cent charge may free a whole cent.
        adjusted = delta
        if settled:
            for key in first.keys() | second.keys():
                new_a = (x - first.get(key, 0)) // MICROS_PER_CENT
                new_b = (y - second.get(key, 0)) // MICROS_PER_CENT
                adjusted = min(adjusted, new_a - new_b)
        result["difference_without_best_event_cents"] = adjusted
    return result


@dataclass(frozen=True)
class _Position:
    event: str
    decision: Decision
    basis: int


def _validate(books: list[Snapshot], forecasts: list[Forecast] | RequestLog, outcomes: list[Outcome]):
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
    seen = set()
    for p in forecasts:
        if not isinstance(p, Forecast):
            raise ValueError("Expected a forecast or a request log")
        key = p.ticker, p.at
        if key in seen:
            raise ValueError("Duplicate forecast")
        seen.add(key)
    if len({p.ticker for p in outcomes}) != len(outcomes):
        raise ValueError("Duplicate outcome")
    if isinstance(forecasts, RequestLog) and any(r.ticker not in last for r in forecasts.attempts):
        raise ValueError("Unmatched request")
    if any(p.ticker not in last for p in chain(forecasts, outcomes)):
        raise ValueError("Unmatched forecast or outcome")
    if any(p.at <= last[p.ticker].at for p in outcomes):
        raise ValueError("A snapshot is at or after settlement")


class _Ledger:
    def __init__(self, limits: Limits):
        self.limits = limits
        self.cash = self.minimum = limits.cash
        self.realized = self.high = self.drawdown = self.fees = self.cost_microusd = 0
        self.peak_open = self.peak_event = self.zero_payout_drawdown = 0
        self.positions: dict[str, _Position] = {}
        self.reserved: Counter[str] = Counter()
        self.by_event: Counter[str] = Counter()
        self.events: set[str] = set()

    @property
    def cost(self) -> int:
        return _round_up(self.cost_microusd)

    @property
    def net_microusd(self) -> int:
        return self.realized * MICROS_PER_CENT - self.cost_microusd

    def _charge(self, event: str, micros: int):
        # Reserve whole cents on cumulative spend, not on every sub-cent call.
        previous = self.cost
        self.cost_microusd += micros
        self.cash -= self.cost - previous
        if self.cash < 0:
            raise ValueError("Recorded request charges exceed available paper cash")
        self.by_event[event] -= micros

    def _record(self):
        self.minimum = min(self.minimum, self.cash)
        current = self.net_microusd
        self.high = max(self.high, current)
        self.drawdown = max(self.drawdown, self.high - current)
        # Cash outside the account is either a settled expense or a still-open
        # debit. Use whole-cent charges here to match the cash reserve. Keep
        # exact sub-cent charges in the loss calculation until the final report.
        open_cost = self.limits.cash + self.realized - self.cost - self.cash
        self.peak_open = max(self.peak_open, open_cost)
        self.zero_payout_drawdown = max(
            self.zero_payout_drawdown, self.high - current + open_cost * MICROS_PER_CENT,
        )

    def update(self, group: Iterable[Outcome | Request], events: dict[str, str]):
        # Settlements precede requests at the same instant, then the book.
        # Drawdown sees one change per group regardless of file order.
        for item in group:
            if isinstance(item, Outcome):
                self._credit(item)
            else:
                self._charge(events[item.ticker], item.cost_microusd)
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
        self.by_event[position.event] += (proceeds - position.basis) * MICROS_PER_CENT

    def execute(self, item: Snapshot, order: Decision) -> str:
        """Reserve all-in cost once. Refuse an oversized fill instead of resizing it."""
        self._charge(item.event, order.cost * MICROS_PER_CENT)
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
        self.peak_event = max(self.peak_event, self.reserved[item.event])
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


def _answers(books: list[Snapshot], forecasts: list[Forecast] | RequestLog, limits: Limits):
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
    books, first, second, outcomes = list(books), collect(first), collect(second), list(outcomes)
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


def _freeze(rule, books, forecasts, limits):
    if isinstance(rule, Strategy):
        source = forecasts if rule.forecasts else ()
        return prepare(rule, books, _answers(books, source, limits))
    return rule


def evaluate(
    books: Iterable[Snapshot],
    forecasts: Iterable[Forecast] = (),
    outcomes: Iterable[Outcome] = (),
    *,
    rule: Rule | Strategy,
    limits: Limits = Limits(),
) -> Report:
    """Compare future outcomes only after decisions, using the given paper limits.

    The latest forecast available by capture time is eligible, up to the age
    limit. The request fee is incurred once per evaluated forecast snapshot,
    even if the answer is missing, stale or later rejected by a cap. Supplying a
    RequestLog replaces that estimate with recorded charges at request time.
    """
    books = list(books)
    forecasts = collect(forecasts)
    outcomes = sorted(outcomes, key=lambda p: p.at)
    _validate(books, forecasts, outcomes)
    if not isinstance(rule, (Rule, Strategy)):
        raise ValueError("Expected a rule or trusted strategy")
    return _evaluate(books, forecasts, outcomes, _freeze(rule, books, forecasts, limits), limits)


def _evaluate(
    books, forecasts, outcomes, rule: Rule | Plan, limits: Limits,
    *, charges: tuple[Request, ...] | None = None,
) -> Report:
    """Explicit charges also fund observation of an unselected forecast rule."""
    ledger = _Ledger(limits)
    plan = rule if isinstance(rule, Plan) else None
    if charges is None and rule.method == "forecast" and isinstance(forecasts, RequestLog):
        charges = forecasts.attempts
    itemized = charges is not None
    calls = charges or ()
    if itemized:
        rule = replace(rule, cost=0)
    scores: dict[str, tuple[int, int]] = {}
    answers = _answers(books, forecasts if rule.method == "forecast" else [], limits)
    events = {b.ticker: b.event for b in books}
    activity = sorted(chain(outcomes, calls), key=lambda p: p.at)
    changes = groupby(activity, key=lambda p: p.at)
    pending = next(changes, None)
    rows = []
    for index, (item, (pct, stale)) in enumerate(zip(books, answers, strict=True)):
        prior_cost = ledger.cost
        while pending and pending[0] <= item.at:
            ledger.update(pending[1], events)
            pending = next(changes, None)
        order = None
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
            order = rule.order(index, item, pct) if isinstance(rule, Plan) else decide(book.quote, rule, pct)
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
                **({"book_issue": item.book_issue or "unspecified"} if item.book is None else {}),
                "side": order.side if order and order.side else None,
                "price_cents": order.price if order and order.side else None,
                "filled": order.filled if filled else 0,
                "fee_cents": order.fee if filled else 0,
                "forecast_cost_cents": ledger.cost - prior_cost,
                "cash_cents": ledger.cash,
                **(plan.details(index) if plan else {}),
            }
        )
    cost_at_last_quote = ledger.cost
    while pending:
        ledger.update(pending[1], events)
        pending = next(changes, None)
    reasons = Counter(r["reason"] for r in rows)
    issues = Counter(r["book_issue"] for r in rows if "book_issue" in r)
    net = None if ledger.positions else ledger.realized - ledger.cost
    best = max([0, *ledger.by_event.values()])
    activity_counts = {}
    if plan:
        activity_counts = {
            "strategy_calls": plan.calls,
            "proposals": sum(p is not None for p in plan.proposals),
        }
    bill = {}
    if itemized:
        bill = {
            "billing": "per_request",
            "requests": len(calls),
            "unanswered_requests": sum(r.answer is None for r in calls),
            "forecast_cost_microusd": ledger.cost_microusd,
            "cost_after_last_quote_cents": ledger.cost - cost_at_last_quote,
            "net_microusd": ledger.net_microusd if net is not None else None,
        }
    return Report(
        {
            "mode": "paper",
            "snapshots": len(rows),
            "adjusted_books": sum(bool(s.book and s.book.adjusted) for s in books),
            "events": len({s.event for s in books}),
            "traded_events": len(ledger.events),
            "trades": reasons["filled"] + reasons["partial"],
            "contracts": sum(r["filled"] for r in rows),
            "reasons": dict(reasons),
            **({"book_issues": dict(issues)} if issues else {}),
            "fees_cents": ledger.fees,
            "forecast_cost_cents": ledger.cost,
            "closed_pnl_cents": ledger.realized,
            "open_positions": len(ledger.positions),
            "open_at_cost_cents": sum(ledger.reserved.values()),
            "peak_open_cost_cents": ledger.peak_open,
            "peak_event_cost_cents": ledger.peak_event,
            "zero_payout_drawdown_cents": _round_up(ledger.zero_payout_drawdown),
            "ending_cash_cents": ledger.cash,
            "min_cash_cents": ledger.minimum,
            "realized_drawdown_cents": _round_up(ledger.drawdown),
            "net_cents": net,
            "without_best_event_cents": (
                (ledger.net_microusd - best) // MICROS_PER_CENT if net is not None else None
            ),
            **activity_counts,
            **bill,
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
