"""Replay a frozen rule on new events after a chronological boundary."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Iterable

from kalshi_toolbox.paper.attribution import explain_gap
from kalshi_toolbox.paper.forecasts import RequestLog, collect
from kalshi_toolbox.paper.strategy import Plan, Strategy
from kalshi_toolbox.paper.study import (
    Forecast,
    Limits,
    Outcome,
    Report,
    Snapshot,
    _evaluate,
    _freeze,
    _validate,
    compare_forecasts,
    differences,
)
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


def _pair(
    inputs, rule: Rule | Plan, other: Rule | Plan | None, limits: Limits,
    *, explain: bool, baseline: dict[str, Report] | None = None,
) -> tuple[dict, dict[str, Report]]:
    """Keep per-market rows local while comparing the same inputs."""
    books, forecasts, outcomes, alternate = inputs
    left = _evaluate(books, forecasts, outcomes, rule, limits)
    reports = {"A": left}
    result = {"summary": left.summary}
    if other is not None:
        if alternate is not None and baseline is None:
            result["paired_forecasts"] = compare_forecasts(
                books, forecasts, alternate, outcomes, limits=limits
            )
        right = _evaluate(books, forecasts if alternate is None else alternate, outcomes, other, limits)
        reports["B"] = right
        result["comparison"] = right.summary
        result.update(differences(left, right, stress=True))
        if explain:
            result["gap_breakdown"] = explain_gap(left, right, outcomes)
    if explain and baseline is not None:
        result["change_from_holdout"] = {
            name: explain_gap(run, baseline[name], outcomes) for name, run in reports.items()
        }
    return result, reports if explain and baseline is None else {}


def check_holdout(
    books: Iterable[Snapshot],
    forecasts: Iterable[Forecast] = (),
    outcomes: Iterable[Outcome] = (),
    *,
    rule: Rule | Strategy,
    other: Rule | Strategy | None = None,
    other_forecasts: Iterable[Forecast] | None = None,
    percent: int | None = None,
    cutoff: datetime | None = None,
    limits: Limits = Limits(),
    explain: bool = False,
    settlement_delay_minutes: int | None = None,
) -> dict:
    """Freeze earlier evidence at the boundary. Score only later event debuts.

    Validation covers the entire input, including ignored snapshots. A later
    listing for an existing event cannot enter the new cohort. The earlier
    ledger stays unresolved if a fill is still open at the boundary. An optional
    delay shifts only later settlement postings in a separate replay.
    """
    books, forecasts, outcomes = list(books), collect(forecasts), list(outcomes)
    _validate(books, forecasts, outcomes)
    outcomes.sort(key=lambda item: item.at)
    if not isinstance(rule, (Rule, Strategy)) or (
        other is not None and not isinstance(other, (Rule, Strategy))
    ):
        raise ValueError("Expected rules or trusted strategies")
    if other_forecasts is not None:
        if not other or rule.method != "forecast" or other.method != "forecast":
            raise ValueError("Two sources require two forecast rules")
        other_forecasts = collect(other_forecasts)
        _validate(books, other_forecasts, outcomes)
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

        def within(rows):
            def include(p):
                return p.ticker in tickers and (p.at < cut) == before

            if isinstance(rows, RequestLog):
                # A request belongs to its start window. Never let a later
                # answer influence an earlier observation or completion count.
                return RequestLog(tuple(
                    replace(r, answer=None) if before and r.answer and r.answer.at >= cut else r
                    for r in rows.attempts if include(r)
                ))
            return [p for p in rows if include(p)]

        return (
            items,
            within(forecasts),
            within(outcomes),
            within(other_forecasts) if other_forecasts is not None else None,
        )

    def freeze(inputs):
        items, source, _, alternate = inputs
        left = _freeze(rule, items, source, limits)
        right = _freeze(other, items, source if alternate is None else alternate, limits)
        return left, right

    # Capture proposals once, in chronological order. A stress pass can
    # change eligibility on a later quote but never gets a new signal.
    prior = evidence(earlier, before=True)
    held = evidence(later, before=False)
    delayed = None
    if settlement_delay_minutes is not None:
        if type(settlement_delay_minutes) is not int or settlement_delay_minutes <= 0:
            raise ValueError("Settlement delay must be positive whole minutes")
        try:
            delay = timedelta(minutes=settlement_delay_minutes)
            shifted = [replace(row, at=row.at.astimezone(timezone.utc) + delay) for row in held[2]]
        except OverflowError:
            raise ValueError("Delayed settlement is outside the calendar") from None
        delayed = (held[0], held[1], shifted, held[3])

    first_pair = _pair(prior, *freeze(prior), limits, explain=explain)[0]
    rule, other = freeze(held)
    holdout, baseline = _pair(held, rule, other, limits, explain=explain)
    results = {
        "split": {
            "cutoff": cut.isoformat(),
            "requested_percent": percent,
            "omitted_later_snapshots": len(books) - len(earlier) - len(later),
        },
        "earlier": first_pair,
        "holdout": holdout,
        "stress": [],
        "skipped_extra_moves_cents": [],
    }
    if delayed is not None:
        case, _ = _pair(delayed, rule, other, limits, explain=explain, baseline=baseline)
        results["delayed"] = {"minutes": settlement_delay_minutes, **case}
    for extra in (1, 2):
        if rule.move + extra > 10 or (other and other.move + extra > 10):
            results["skipped_extra_moves_cents"].append(extra)
            continue
        left = replace(rule, move=rule.move + extra)
        right = replace(other, move=other.move + extra) if other else None
        stress, _ = _pair(held, left, right, limits, explain=explain, baseline=baseline)
        results["stress"].append({"extra_move_cents": extra, **stress})
    return results
