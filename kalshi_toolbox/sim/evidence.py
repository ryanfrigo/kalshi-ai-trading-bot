"""Paired forecast evaluation on exactly the same simulated binary fills."""

from __future__ import annotations

import random
from collections import defaultdict
from math import fsum
from statistics import quantiles

from kalshi_toolbox.sim.exchange import parse_ts
from kalshi_toolbox.utils.order_evidence import identifier

MIN_BINARY = 30
MIN_GROUPS = 10
RESAMPLES = 2000


def _event(trade: dict) -> str | None:
    try:
        return identifier(trade.get("event_ticker"))
    except ValueError:
        return None


def _linked_groups(daily: dict, event_days: dict) -> list[tuple[float, int]]:
    """Group UTC days linked by a shared event, including indirect connections."""
    neighbors = defaultdict(set)
    for dates in event_days.values():
        first = min(dates)
        for day in dates:
            neighbors[first].add(day)
            neighbors[day].add(first)
    groups = []
    seen = set()
    for first in sorted(daily):
        if first in seen:
            continue
        todo, gains = [first], []
        while todo:
            day = todo.pop()
            if day not in seen:
                seen.add(day)
                gains.extend(daily[day])
                todo.extend(neighbors[day] - seen)
        groups.append((fsum(gains), len(gains)))
    return groups


def paired_scores(trades: list[dict]) -> dict:
    """Compare the same settled predictions at trade and equal-event weights.

    Each bootstrap draw keeps entire events and UTC entry days together. Shared
    drivers across different groups can still make the interval too narrow.
    """
    daily, events, event_days = defaultdict(list), defaultdict(list), defaultdict(set)
    model, book, missing = [], [], 0
    for trade in trades:
        if trade["how"] != "settled" or trade["won"] is None or trade.get("est_prob") is None:
            continue
        entered = parse_ts(trade["opened"])
        if parse_ts(trade["closed"]) <= entered:
            raise ValueError("A settlement did not follow entry")
        outcome = float(trade["won"])
        model.append((trade["est_prob"] - outcome) ** 2)
        book.append((trade["price"] - outcome) ** 2)
        gain = book[-1] - model[-1]
        day = entered.date()
        daily[day].append(gain)
        event = _event(trade)
        if event is None:
            missing += 1
        else:
            events[event].append(gain)
            event_days[event].add(day)

    n = len(model)
    groups = [] if missing else _linked_groups(daily, event_days)
    scores = {
        "paired_n": n,
        "entry_days": len(daily),
        "paired_events": None if missing else len(events),
        "unlinked_pairs": missing,
        "paired_groups": None if missing else len(groups),
        "largest_group_n": None if missing else max((size for _, size in groups), default=0),
        "brier_gain": None,
        "brier_gain_per_event": None,
        "brier_gain_ci95": None,
        "interval_available": n >= MIN_BINARY and len(groups) >= MIN_GROUPS,
    }
    if n:
        scores.update(
            brier_model=round(fsum(model) / n, 4),
            brier_book=round(fsum(book) / n, 4),
            brier_gain=round((fsum(book) - fsum(model)) / n, 5),
        )
        if not missing:
            mean_sum = fsum(fsum(values) / len(values) for values in events.values())
            scores["brier_gain_per_event"] = round(mean_sum / len(events), 5)
    if scores["interval_available"]:
        rng = random.Random(0)
        samples = []
        for _ in range(RESAMPLES):
            draw = rng.choices(groups, k=len(groups))
            samples.append(fsum(gain for gain, _ in draw) / sum(size for _, size in draw))
        cuts = quantiles(samples, n=40, method="inclusive")
        scores["brier_gain_ci95"] = [round(cuts[0], 5), round(cuts[-1], 5)]
    return scores


def concentration(trades: list[dict]) -> dict:
    """Remove the highest net contribution in each grouping at original fills.

    The two exclusions are independent. Reuse neither freed cash nor the
    opportunity to trade again. An incomplete event map is unusable, including
    when only a single market lacks an identifier.
    """
    days = defaultdict(int)
    events = defaultdict(int)
    complete = True
    for trade in trades:
        cents = round(100 * trade["pnl"])
        days[parse_ts(trade["opened"]).date()] += cents
        event = _event(trade)
        if event is not None:
            events[event] += cents
        else:
            complete = False

    def excluding_best(groups):
        if len(groups) < 2:
            return None
        return (sum(groups.values()) - max(groups.values())) / 100

    return {
        "closed_days": len(days),
        "closed_events": len(events) if complete else None,
        "pnl_ex_best_day": excluding_best(days),
        "pnl_ex_best_event": excluding_best(events) if complete else None,
    }


def assess_coverage(summary: dict) -> None:
    """Separate sample size from completeness for the legacy verdict field.

    A complete sample can still be biased, imprecise or unprofitable.
    """
    gaps = [
        key
        for key in (
            "unreadable_snapshots",
            "missing_days",
            "invalid_outcomes",
            "open",
            "depth_missing",
            "unlinked_pairs",
        )
        if summary.get(key)
    ]
    if summary["binary_settled"] > summary["paired_n"]:
        gaps.append("missing_forecasts")
    if not summary["fills"]:
        gaps.append("no_fills")
    summary["coverage_flags"] = gaps
    summary["enough_to_judge"] = summary["interval_available"] and not gaps
