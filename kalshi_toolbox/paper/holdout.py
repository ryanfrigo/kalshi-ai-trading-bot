"""Replay a frozen rule on new events after a chronological boundary."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from typing import Iterable

from kalshi_toolbox.paper.study import Forecast, Limits, Outcome, Snapshot, _validate, evaluate
from kalshi_toolbox.workbench import Rule


def _boundary(first: dict[str, datetime], percent: int | None, cutoff: datetime | None) -> datetime:
    if (percent is None) == (cutoff is None):
        raise ValueError("Choose one holdout percentage or timestamp")
    if percent is not None:
        if type(percent) is not int or not 1 <= percent <= 99:
            raise ValueError("Holdout percentage must be an integer from 1 to 99")
        count = (len(first) * percent + 99) // 100
        cutoff = sorted(first.values())[-count]
    if not isinstance(cutoff, datetime) or cutoff.utcoffset() is None:
        raise ValueError("Holdout timestamp requires a timezone")
    try:
        return cutoff.astimezone(timezone.utc)
    except OverflowError:
        raise ValueError("Invalid holdout timestamp") from None


def _pair(inputs, rule: Rule, other: Rule | None, limits: Limits) -> dict:
    """Each rule starts fresh. Only one common event is removed for paired stress."""
    left = evaluate(*inputs, rule=rule, limits=limits)
    result = {"summary": left.summary}
    if other is None:
        return result
    right = evaluate(*inputs, rule=other, limits=limits)
    result["comparison"] = right.summary
    a, b = left.summary["net_cents"], right.summary["net_cents"]
    difference = adjusted = None
    if a is not None and b is not None:
        difference = a - b
        keys = left._by_event.keys() | right._by_event.keys()
        best = max((left._by_event.get(k, 0) - right._by_event.get(k, 0) for k in keys), default=0)
        adjusted = difference - max(0, best)
    result["net_difference_cents"] = difference
    result["difference_without_best_event_cents"] = adjusted
    return result


def check_holdout(
    books: Iterable[Snapshot],
    forecasts: Iterable[Forecast] = (),
    outcomes: Iterable[Outcome] = (),
    *,
    rule: Rule,
    other: Rule | None = None,
    percent: int | None = None,
    cutoff: datetime | None = None,
    limits: Limits = Limits(),
) -> dict:
    """Freeze earlier evidence at the boundary. Score only later event debuts.

    Validation covers the entire input, including ignored snapshots. A later
    listing for an existing event cannot enter the new cohort. The earlier
    ledger stays unresolved if a fill is still open at the boundary.
    """
    books, forecasts, outcomes = list(books), list(forecasts), list(outcomes)
    _validate(books, forecasts, outcomes)
    first: dict[str, datetime] = {}
    for item in books:
        first.setdefault(item.event, item.at)
    cut = _boundary(first, percent, cutoff)
    earlier = [item for item in books if item.at < cut]
    later = [item for item in books if first[item.event] >= cut]
    if not earlier or not later:
        raise ValueError("Need new events on both sides of the boundary. Tied times stay together.")

    def evidence(items, *, before):
        tickers = {item.ticker for item in items}
        return (
            items,
            [p for p in forecasts if p.ticker in tickers and (p.at < cut) == before],
            [o for o in outcomes if o.ticker in tickers and (o.at < cut) == before],
        )

    held = evidence(later, before=False)
    results = {
        "split": {
            "cutoff": cut.isoformat(),
            "requested_percent": percent,
            "omitted_later_snapshots": len(books) - len(earlier) - len(later),
        },
        "earlier": _pair(evidence(earlier, before=True), rule, other, limits),
        "holdout": _pair(held, rule, other, limits),
        "stress": [],
        "skipped_extra_moves_cents": [],
    }
    for extra in (1, 2):
        if rule.move + extra > 10 or (other and other.move + extra > 10):
            results["skipped_extra_moves_cents"].append(extra)
            continue
        left = replace(rule, move=rule.move + extra)
        right = replace(other, move=other.move + extra) if other else None
        results["stress"].append({"extra_move_cents": extra, **_pair(held, left, right, limits)})
    return results
