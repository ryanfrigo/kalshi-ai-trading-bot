"""Compare two predetermined rules across disjoint event cohorts.

Only complete earlier cohorts inform a choice. The person running the study
must fix the event universe, observation schedule and rules independently of
outcomes. Each cohort starts with an independent budget.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime
from heapq import heappop, heappush
from typing import Iterable

from kalshi_toolbox.paper.forecasts import Forecast, Request, RequestLog, collect
from kalshi_toolbox.paper.strategy import Plan, Strategy
from kalshi_toolbox.paper.study import (
    MICROS_PER_CENT,
    Limits,
    Outcome,
    Snapshot,
    _answers,
    _evaluate,
    _freeze,
    _round_up,
    _validate,
    differences,
)
from kalshi_toolbox.workbench import Rule


@dataclass
class _Window:
    books: list[Snapshot]
    answers: list[Forecast]
    outcomes: list[Outcome]
    charges: tuple[Request, ...]
    plans: dict[str, Rule | Plan]
    ready: datetime | None

    def run(self, name: str, extra: int, limits: Limits, *, monitor=False):
        plan = self.plans[name]
        # Monitoring both rules costs money even when the selected rule
        # ignores forecasts. Bill attempts once, at their original times.
        charges = self.charges if monitor or plan.method == "forecast" else None
        return _evaluate(
            self.books, self.answers, self.outcomes, replace(plan, move=plan.move + extra),
            limits, charges=charges,
        )


def _bills(books, source, rules):
    costs = {rule.cost for rule in rules.values() if rule.method == "forecast"}
    if isinstance(source, RequestLog):
        if not costs:
            raise ValueError("Recorded requests need at least one forecast rule")
        return source.attempts
    if costs and not source:
        raise ValueError("A forecast rule needs recorded forecasts or a request log")
    if len(costs) > 1:
        raise ValueError("Use the same cost for a shared forecast source")
    cents = next(iter(costs), 0)
    if not cents:
        return ()
    # Evaluate the same stream independently of fills, including skipped quotes.
    return tuple(Request(f"quote-{i}", item.ticker, item.at, cents * MICROS_PER_CENT, None)
                 for i, item in enumerate(books))


def _windows(books, source, outcomes, rules, limits, count):
    first = {}
    closes = {}
    for book in books:
        first.setdefault(book.event, book.at)
        if closes.setdefault(book.ticker, book.close) != book.close:
            raise ValueError("Changing market close")
    if any(p.at < closes[p.ticker] for p in outcomes):
        raise ValueError("Outcome before close")
    times = sorted(set(first.values()))
    if type(count) is not int or not 2 <= count < len(times):
        raise ValueError("Need a warmup and at least two test windows with distinct event debuts")
    bucket = {t: i * (count + 1) // len(times) for i, t in enumerate(times)}
    indices = [[] for _ in range(count + 1)]
    membership = {}
    for i, book in enumerate(books):
        index = bucket[first[book.event]]
        indices[index].append(i)
        membership[book.ticker] = index

    def partition(items):
        groups = defaultdict(list)
        for item in items:
            groups[membership[item.ticker]].append(item)
        return groups

    charges = partition(_bills(books, source, rules))
    answers = partition(source)
    payouts = partition(outcomes)
    # A later listing in an earlier event can overlap another cohort. Call
    # trusted functions in global quote order, never in cohort or stress order.
    frozen = {name: _freeze(rule, books, source, limits) for name, rule in rules.items()}
    for j, items in enumerate(indices):
        snapshots = [books[i] for i in items]
        plans = {}
        for name, plan in frozen.items():
            if isinstance(plan, Plan):
                calls = sum(
                    s.book is not None and (plan.method != "forecast" or pct is not None)
                    for s, (pct, _) in zip(snapshots, _answers(snapshots, answers[j], limits), strict=True)
                )
                plan = replace(plan, proposals=tuple(plan.proposals[i] for i in items), calls=calls)
            plans[name] = plan
        ready = None
        if len(payouts[j]) == len({b.ticker for b in snapshots}):
            ready = max(item.at for item in payouts[j] + charges[j])
        yield _Window(snapshots, answers[j], payouts[j], tuple(charges[j]), plans, ready)


def _row(window, limits, *, warmup, eligible, prior_gap):
    start = window.books[0].at
    choice = "B" if prior_gap > 0 else "A"
    a = window.run("A", 0, limits)
    b = window.run("B", 0, limits)
    complete = window.ready is not None
    micros = sum(r.cost_microusd for r in window.charges)
    row = {
        "start": start.isoformat(),
        "events": len({book.event for book in window.books}),
        "markets": len({book.ticker for book in window.books}),
        "monitoring_cents": _round_up(micros),
        "monitoring_microusd": micros,
        "a_cents": a.summary["net_cents"] if complete else None,
        "b_cents": b.summary["net_cents"] if complete else None,
    }
    if not warmup:
        selected = window.run(choice, 0, limits, monitor=True)
        row.update(
            choice=choice, eligible_windows=eligible,
            prior_gap_cents=prior_gap if eligible else None,
            selected_cents=selected.summary["net_cents"] if complete else None,
        )
    return row


def _rows(cohorts, limits):
    # Windows can finish out of order. Results arriving exactly at the
    # decision timestamp are unavailable until a subsequent decision.
    pending = []
    eligible = gap = 0
    for i, window in enumerate(cohorts):
        while pending and pending[0][0] < window.books[0].at:
            _, change = heappop(pending)
            eligible += 1
            gap += change
        row = _row(window, limits, warmup=i == 0, eligible=eligible, prior_gap=gap)
        if window.ready is not None:
            heappush(pending, (window.ready, row["b_cents"] - row["a_cents"]))
        yield row


def _totals(windows, rows, limits, extra, setup):
    chosen = base = positives = largest = 0
    for window, row in zip(windows, rows, strict=True):
        # Keep the original choice at worse prices. Never retune in hindsight.
        selected = window.run(row["choice"], extra, limits, monitor=True)
        baseline = window.run("A", extra, limits)
        comparison = differences(selected, baseline, stress=True)
        gap = comparison["net_difference_cents"]
        largest = max(largest, gap - comparison["difference_without_best_event_cents"])
        positives += gap > 0
        chosen += selected.summary["net_cents"]
        base += baseline.summary["net_cents"]
    return {
        "extra_cents": extra, "selected_cents": chosen, "baseline_cents": base,
        "gap_cents": chosen - base, "gap_without_best_event_cents": chosen - base - largest,
        "gap_after_setup_cents": chosen - base - setup,
        "gap_after_setup_without_best_event_cents": chosen - base - largest - setup,
        "monitoring_cents": sum(row["monitoring_cents"] for row in rows),
        "monitoring_microusd": sum(row["monitoring_microusd"] for row in rows),
        "positive_windows": positives,
    }


def walk_forward(
    books: Iterable[Snapshot], forecasts: Iterable[Forecast] = (), outcomes: Iterable[Outcome] = (),
    *, rule: Rule | Strategy, other: Rule | Strategy, windows: int = 3, limits: Limits = Limits(),
) -> dict:
    """Does selecting the historical winner beat always using A?

    Split distinct first event times into a warmup and test windows. Keep each
    event whole, wait for all its cohort's results and bills, and use A on ties
    or without prior evidence. Each test gets fresh paper cash. The selector
    observes both candidates on one shared forecast stream even when it buys
    nothing. Summary gaps are in cents using separate budgets per window.
    """
    rules = {"A": rule, "B": other}
    if not all(isinstance(item, (Rule, Strategy)) for item in rules.values()):
        raise ValueError("Expected two rules or trusted strategies")
    books, source = list(books), collect(forecasts)
    outcomes = sorted(outcomes, key=lambda item: item.at)
    _validate(books, source, outcomes)
    cohorts = list(_windows(books, source, outcomes, rules, limits, windows))
    missing = len({book.ticker for book in books}) - len(outcomes)
    warmup, *rows = _rows(cohorts, limits)
    remaining = 10 - max(rule.move, other.move)
    result = {
        "mode": "paper", "status": "pending" if missing else "complete", "missing": missing,
        "warmup": warmup, "windows": rows, "summary": None, "stress": [],
        "skipped_extra_cents": [n for n in (1, 2) if n > remaining],
    }
    if not missing:
        setup = warmup["monitoring_cents"]
        result["summary"] = _totals(cohorts[1:], rows, limits, 0, setup)
        result["stress"] = [
            _totals(cohorts[1:], rows, limits, extra, setup)
            for extra in (1, 2) if extra <= remaining
        ]
    return result
