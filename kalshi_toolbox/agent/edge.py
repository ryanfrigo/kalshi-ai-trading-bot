"""Compare recorded forecasts, prices and outcomes on a selected sample.

Time order is necessary for a forward comparison. It does not establish
out-of-sample validity or profitability. Account reports take normalized
settlements and verify cash by order before scoring. The pure price comparison
without settlements is an equal-weight, pre-fee description of supplied rows.
No account requests, file access or order operations.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional

from kalshi_toolbox.agent.forecast_scores import (
    binary_result,
    brier_score as brier_score,
    entry_price,
    forecast_summary,
    log_loss as log_loss,
)
from kalshi_toolbox.agent.learnings import unassigned_settlements
from kalshi_toolbox.agent.outcome_review import disputed_outcomes
from kalshi_toolbox.agent.sample_cash import net_per_contract, sample_cash
from kalshi_toolbox.utils.execution_time import execution_time

# Minimum descriptive sample. The account check also counts distinct events.
_MIN_EDGE_N = 10


# ---------------------------------------------------------------------------
# Settled-record helpers
# ---------------------------------------------------------------------------

def _settled(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Records whose ``outcome`` is filled (the market resolved)."""
    return [r for r in records if r.get("outcome")]


def _edge_stats(records: List[Dict[str, Any]], *, verified: bool = False) -> Optional[Dict[str, Any]]:
    """Core edge-vs-book stats over settled records carrying a ``price``.

    Treat the recorded entry price as a probability benchmark for the side
    purchased. It can differ from the quote observed before a decision.
        realized_winrate = mean(o)
        mean_implied      = mean(price)
        edge_vs_book      = realized_winrate − mean_implied
        pnl_per_contract  = verified net dollars / units in an account report
                            or mean(o − price) for a pre-fee comparison

    Returns ``{n, realized_winrate, mean_implied, edge_vs_book,
    pnl_per_contract}`` or ``None`` if nothing is scorable. Pure.
    """
    scorable = [r for r in records if binary_result(r) and entry_price(r) is not None]
    n = len(scorable)
    if n == 0:
        return None
    o_sum = sum(r["outcome"]["won"] for r in scorable)
    price_sum = math.fsum(float(r["price"]) for r in scorable)
    realized_winrate = o_sum / n
    mean_implied = price_sum / n
    return {
        "n": n,
        "realized_winrate": round(realized_winrate, 4),
        "mean_implied": round(mean_implied, 4),
        "edge_vs_book": round(realized_winrate - mean_implied, 4),
        "pnl_per_contract": net_per_contract(scorable) if verified else round((o_sum - price_sum) / n, 4),
    }


def edge_vs_book(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare win frequency to entry prices, equally weighting trades before fees."""
    return _grouped(records, verified=False)


def _grouped(records: list[dict], *, verified: bool) -> dict:
    settled = _settled(records)
    by_category: Dict[str, Dict[str, Any]] = {}
    by_side: Dict[str, Dict[str, Any]] = {}

    cat_groups: Dict[str, List[Dict[str, Any]]] = {}
    side_groups: Dict[str, List[Dict[str, Any]]] = {}

    def label_for(value: object) -> str:
        if isinstance(value, str) and value.strip() and value.isprintable():
            return value
        return "unknown"

    for r in settled:
        cat_groups.setdefault(label_for(r.get("category")), []).append(r)
        side_groups.setdefault(label_for(r.get("side")), []).append(r)

    for label, group in cat_groups.items():
        stats = _edge_stats(group, verified=verified)
        if stats is not None:
            by_category[label] = stats
    for label, group in side_groups.items():
        stats = _edge_stats(group, verified=verified)
        if stats is not None:
            by_side[label] = stats

    return {
        "overall": _edge_stats(settled, verified=verified),
        "by_category": by_category,
        "by_side": by_side,
    }


# ---------------------------------------------------------------------------
# Forward-only split — the out-of-sample honesty guard
# ---------------------------------------------------------------------------

def _parse_ts(value: Any, *, require_zone: bool = False) -> Optional[datetime]:
    """Only legacy comparisons may assume UTC. Account evidence needs an explicit offset."""
    if require_zone:
        try:
            return execution_time(value)
        except ValueError:
            return None
    if not isinstance(value, str) or len(value) > 50:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.utcoffset() is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _settled_at(rec: dict, *, require_receipt: bool) -> Optional[datetime]:
    """Account reports cannot borrow a settlement time from a journal note."""
    outcome = rec.get("outcome")
    if not isinstance(outcome, dict):
        return None
    settled = _parse_ts(outcome.get("settled_time"), require_zone=require_receipt)
    return settled if require_receipt else settled or _parse_ts(rec.get("settled_time"))


def forward_only(records: List[Dict[str, Any]], *,
                 require_receipt: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    """Classify settled records by timestamp order.

    Resolution following a trade is a timing check only. Missing or ambiguous
    times are unknown. A resolution at or before the trade is suspect.
    """
    forward: List[Dict[str, Any]] = []
    suspect: List[Dict[str, Any]] = []
    unknown: List[Dict[str, Any]] = []
    for rec in _settled(records):
        traded_at = _parse_ts(rec.get("ts"), require_zone=require_receipt)
        resolved_at = _settled_at(rec, require_receipt=require_receipt)
        if traded_at is None or resolved_at is None:
            unknown.append(rec)
        elif resolved_at > traded_at:
            forward.append(rec)
        else:
            suspect.append(rec)
    return {"forward": forward, "suspect": suspect, "unknown": unknown}


# ---------------------------------------------------------------------------
# Edge report — the honest, gated verdict
# ---------------------------------------------------------------------------

_FORECAST_REVIEW = (
    "FORECAST REVIEW REQUIRED. The matched sample has incomplete forecast or price coverage. "
    "Cash and win-rate statistics are separate from forecast accuracy."
)


def _verdict(forward_records: List[Dict[str, Any]], *, complete: bool = True) -> str:
    """Describe the raw, equally weighted sample before fees and sizing."""
    n = len(forward_records)
    if n < _MIN_EDGE_N:
        return (
            f"INSUFFICIENT DATA (n={n} forward-settled trades; "
            f"need >={_MIN_EDGE_N} to assess edge honestly)"
        )
    stats = _edge_stats(forward_records)
    if stats is None or stats["n"] < _MIN_EDGE_N:
        # Forward trades exist but lack prices — cannot measure edge-vs-book.
        return (
            f"INSUFFICIENT DATA (n={n} forward trades but too few carry a "
            f"fill price to measure edge vs. book)"
        )
    if stats["n"] != n:
        return "REVIEW REQUIRED. Some forward results or entry prices are missing or invalid."
    edge = stats["edge_vs_book"]
    pts = edge * 100.0
    if edge > 0:
        if not complete:
            return _FORECAST_REVIEW
        return (
            f"BEATING THE BOOK by {pts:.1f} pts over {stats['n']} forward trades "
            f"(won {stats['realized_winrate']:.0%} vs. {stats['mean_implied']:.0%} "
            f"implied, before fees and sizing)"
        )
    return (
        f"NO MEASURED EDGE (n={stats['n']} forward trades; won "
        f"{stats['realized_winrate']:.0%} vs. {stats['mean_implied']:.0%} implied, "
        f"edge {pts:+.1f} pts)"
    )


def _account_verdict(stats: dict | None, cash: dict | None, *, threshold: int, complete: bool) -> str:
    """Describe this matched sample only. An event count cannot establish independence."""
    if not stats or not cash or stats["n"] < threshold:
        return f"INSUFFICIENT DATA (need {threshold} verified forward trades)"
    if Decimal(cash["net_dollars"]) <= 0:
        return "NO MEASURED EDGE. The matched sample is flat or negative after fees."
    if stats["edge_vs_book"] <= 0:
        return "NO MEASURED EDGE on win rate. The matched sample earned cash after fees."
    if cash["events"] is None or cash["events"] < threshold:
        return f"INSUFFICIENT DATA (need {threshold} distinct verified events)"
    if Decimal(cash["net_without_best_event"]) <= 0:
        return "CONCENTRATED RESULT. Removing the best event erases the profit after fees."
    if not complete:
        return _FORECAST_REVIEW
    return (
        f"BEATING THE BOOK in this sample by {stats['edge_vs_book'] * 100:.1f} win-rate points "
        f"across {cash['events']} events. The matched sample earned ${cash['net_dollars']} "
        "after fees. This does not establish future performance."
    )


def edge_report(records: List[Dict[str, Any]], date: str, *,
                settlements: Optional[List[dict]] = None) -> Dict[str, Any]:
    """Report raw timing counts and the metrics for the eligible subset.

    With settlements, n_scored excludes any forward outcome that cannot be
    reconstructed. Win-rate and calibration still weight each forecast once.
    Each pnl_per_contract field instead divides that group's verified net
    settlement dollars by its contract quantity. The best-event stress drops
    all included orders for that event, even across multiple markets.
    Forecast coverage describes only this eligible sample. Missing predictions
    never remove a row from verified cash. Paired scores compare the recorded
    model and entry price on the same rows, once per order.
    """
    split = forward_only(records, require_receipt=settlements is not None)
    forward = split["forward"]
    coverage = {}
    scored = forward
    disputed = set()
    if settlements is not None:
        disputed = disputed_outcomes(records, settlements)
        excluded = {id(records[i]) for i in disputed}
        scored = [row for row in forward if id(row) not in excluded]
    scores = forecast_summary(scored)
    complete = scores["forecast_coverage"]["paired"] == len(scored)
    comparison = _grouped(scored, verified=settlements is not None)
    if settlements is None:
        verdict = _verdict(forward, complete=complete)
    else:
        missing = unassigned_settlements(records, settlements)
        unchecked = len(forward) - len(scored)
        cash = sample_cash(scored, settlements)
        coverage = {
            "unassigned_settlements": missing,
            "unverified_outcomes": unchecked,
            "unverified_excluded": len(disputed) - unchecked,
            "n_scored": len(scored),
            "settled_cash": cash,
        }
        if disputed:
            verdict = (
                "ATTRIBUTION REVIEW REQUIRED. Recheck reported outcomes against original "
                "settlements. Disputed rows are excluded from all scores."
            )
        elif missing:
            verdict = (
                "ATTRIBUTION REVIEW REQUIRED. Verify unassigned buys and older outcomes. "
                "The metrics describe only the scored journal sample."
            )
        elif split["suspect"] or split["unknown"]:
            verdict = (
                "TIMING REVIEW REQUIRED. Check excluded trades and resolution times. "
                "Scores cover only the verified forward sample."
            )
        else:
            verdict = _account_verdict(
                comparison["overall"], cash, threshold=_MIN_EDGE_N, complete=complete,
            )
    return {
        **coverage,
        "date": date,
        "n_settled": len(_settled(records)),
        "n_forward": len(forward),
        "n_suspect": len(split["suspect"]),
        "n_unknown": len(split["unknown"]),
        **scores,
        "edge_vs_book": comparison,
        "verdict": verdict,
    }
