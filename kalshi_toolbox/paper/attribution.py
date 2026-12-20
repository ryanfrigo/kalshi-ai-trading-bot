"""Reconcile the aggregate change from a reference paper replay to a new one."""

from __future__ import annotations

from typing import Iterable

from kalshi_toolbox.paper.study import MICROS_PER_CENT, Outcome, Report


def _fills(report: Report, answers: dict[str, bool]) -> dict:
    """The study allows at most one filled order per ticker."""
    fills = {}
    gross = fees = contracts = 0
    for row in report.rows:
        count = row["filled"]
        if not count:
            continue
        ticker = row["ticker"]
        if ticker in fills or ticker not in answers:
            raise ValueError("Expected one fill and a settlement for each traded market")
        won = (row["side"] == "yes") == answers[ticker]
        unit = (100 if won else 0) - row["price_cents"]
        fills[ticker] = (row, unit)
        contracts += count
        gross += count * unit
        fees += row["fee_cents"]
    summary = report.summary
    if (contracts != summary["contracts"] or fees != summary["fees_cents"]
            or gross - fees != summary["closed_pnl_cents"]):
        raise ValueError("Fill and settlement evidence does not reconcile with the paper ledger")
    return fills


def _forecast_cost(report: Report) -> int:
    s = report.summary
    return s.get("forecast_cost_microusd", s["forecast_cost_cents"] * MICROS_PER_CENT)


def explain_gap(left: Report, right: Report, outcomes: Iterable[Outcome]) -> dict | None:
    """Signed components of left minus right. Return no estimates with open risk.

    Pair up to the smaller fill on the same ticker and side, even at different
    times. Attribute remaining units at their own settlement payout less entry
    price. Changes in trading fees and forecast spend stay separate.
    """
    if left.summary["net_cents"] is None or right.summary["net_cents"] is None:
        return None
    for a, b in zip(left.rows, right.rows, strict=True):
        if any(a[k] != b[k] for k in ("event", "ticker", "at")):
            raise ValueError("Use two replays of the same sequence of markets and times")
    answers = {}
    for outcome in outcomes:
        if outcome.ticker in answers:
            raise ValueError("Duplicate settlement")
        answers[outcome.ticker] = outcome.yes
    new, old = _fills(left, answers), _fills(right, answers)
    common = retimed = switched = added = removed = 0
    price = extra = dropped = 0
    for ticker in new.keys() | old.keys():
        a, unit_a = new.get(ticker, (None, 0))
        b, unit_b = old.get(ticker, (None, 0))
        shared = 0
        if a and b:
            if a["side"] == b["side"]:
                shared = min(a["filled"], b["filled"])
                common += shared
                if a["at"] != b["at"]:
                    retimed += shared
                price += shared * (b["price_cents"] - a["price_cents"])
            else:
                switched += 1
        if a:
            added += a["filled"] - shared
            extra += (a["filled"] - shared) * unit_a
        if b:
            removed += b["filled"] - shared
            dropped -= (b["filled"] - shared) * unit_b

    current, prior = left.summary, right.summary
    fees = prior["fees_cents"] - current["fees_cents"]
    calls = prior["forecast_cost_cents"] - current["forecast_cost_cents"]
    micros = _forecast_cost(right) - _forecast_cost(left)
    subtotal = price + extra + dropped + fees
    if subtotal + calls != current["net_cents"] - prior["net_cents"]:
        raise ValueError("Components do not reconcile with net P&L")
    return {
        "common_contracts": common, "retimed_contracts": retimed, "price_cents": price,
        "added_contracts": added, "added_gross_cents": extra,
        "removed_contracts": removed, "removed_gross_cents": dropped,
        "switched_markets": switched, "fee_effect_cents": fees, "forecast_effect_cents": calls,
        "net_cents": subtotal + calls, "forecast_effect_microusd": micros,
        "net_microusd": subtotal * MICROS_PER_CENT + micros,
    }
