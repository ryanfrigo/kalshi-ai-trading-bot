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

from kalshi_toolbox.agent.learnings import calibration_table, unassigned_settlements
from kalshi_toolbox.agent.outcome_review import disputed_outcomes
from kalshi_toolbox.agent.sample_cash import net_per_contract, sample_cash

# Minimum descriptive sample. The account check also counts distinct events.
_MIN_EDGE_N = 10


# ---------------------------------------------------------------------------
# Settled-record helpers
# ---------------------------------------------------------------------------

def _settled(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Records whose ``outcome`` is filled (the market resolved)."""
    return [r for r in records if r.get("outcome")]


def _outcome_o(rec: Dict[str, Any]) -> float:
    """Binary outcome for MY side: 1.0 if my side won, else 0.0."""
    return 1.0 if rec["outcome"].get("won") else 0.0


# ---------------------------------------------------------------------------
# 1. Brier score — mean squared error of probability vs. outcome
# ---------------------------------------------------------------------------

def brier_score(records: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Mean (p − o)^2 over settled records carrying an ``est_prob``.

    ``p`` = my estimated probability MY side wins; ``o`` = 1.0 if it won else
    0.0. Lower is better (0 = perfect, 0.25 = a coin-flip 50% guess, 1 = always
    maximally wrong). Returns ``{value, n}`` or ``None`` when no scorable record
    exists. Pure / deterministic.
    """
    scorable = [r for r in _settled(records) if r.get("est_prob") is not None]
    n = len(scorable)
    if n == 0:
        return None
    total = 0.0
    for r in scorable:
        p = float(r["est_prob"])
        o = _outcome_o(r)
        total += (p - o) ** 2
    return {"value": total / n, "n": n}


# ---------------------------------------------------------------------------
# 2. Log loss — log scoring rule
# ---------------------------------------------------------------------------

def log_loss(records: List[Dict[str, Any]], eps: float = 1e-15) -> Optional[Dict[str, Any]]:
    """Mean −[o·ln(p) + (1−o)·ln(1−p)] over settled records with ``est_prob``.

    ``p`` is clipped to ``[eps, 1−eps]`` so a confidently-wrong 0/1 prediction
    yields a large-but-finite penalty instead of infinity. Lower is better.
    Returns ``{value, n}`` or ``None`` when no scorable record exists.
    Pure / deterministic.
    """
    scorable = [r for r in _settled(records) if r.get("est_prob") is not None]
    n = len(scorable)
    if n == 0:
        return None
    total = 0.0
    for r in scorable:
        p = min(max(float(r["est_prob"]), eps), 1.0 - eps)
        o = _outcome_o(r)
        total += -(o * math.log(p) + (1.0 - o) * math.log(1.0 - p))
    return {"value": total / n, "n": n}


# ---------------------------------------------------------------------------
# 3. Edge vs. book — did my fills beat the price the book charged?
# ---------------------------------------------------------------------------

def _edge_stats(records: List[Dict[str, Any]], *, verified: bool = False) -> Optional[Dict[str, Any]]:
    """Core edge-vs-book stats over settled records carrying a ``price``.

    The price I paid for my side is the book's implied probability for that
    side. So:
        realized_winrate = mean(o)
        mean_implied      = mean(price)
        edge_vs_book      = realized_winrate − mean_implied
        pnl_per_contract  = verified net dollars / units in an account report
                            or mean(o − price) for a pre-fee comparison

    Returns ``{n, realized_winrate, mean_implied, edge_vs_book,
    pnl_per_contract}`` or ``None`` if nothing is scorable. Pure.
    """
    scorable = [r for r in _settled(records) if r.get("price") is not None]
    n = len(scorable)
    if n == 0:
        return None
    o_sum = 0.0
    price_sum = 0.0
    for r in scorable:
        o = _outcome_o(r)
        price = float(r["price"])
        o_sum += o
        price_sum += price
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
    for r in settled:
        cat_groups.setdefault(r.get("category") or "unknown", []).append(r)
        side_groups.setdefault(r.get("side") or "unknown", []).append(r)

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
# 4. Forward-only split — the out-of-sample honesty guard
# ---------------------------------------------------------------------------

def _parse_ts(value: Any, *, require_zone: bool = False) -> Optional[datetime]:
    """Only legacy comparisons may assume UTC. Account evidence needs an explicit offset."""
    if not isinstance(value, str) or len(value) > 50 or (require_zone and "T" not in value):
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.utcoffset() is None:
        return None if require_zone else dt.replace(tzinfo=timezone.utc)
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
# 5. Edge report — the honest, gated verdict
# ---------------------------------------------------------------------------

def _verdict(forward_records: List[Dict[str, Any]]) -> str:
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
    edge = stats["edge_vs_book"]
    pts = edge * 100.0
    if edge > 0:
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


def _account_verdict(stats: dict | None, cash: dict | None, *, threshold: int) -> str:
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
    """
    split = forward_only(records, require_receipt=settlements is not None)
    forward = split["forward"]
    coverage = {}
    scored = forward
    if settlements is None:
        comparison = edge_vs_book(forward)
        verdict = _verdict(forward)
    else:
        missing = unassigned_settlements(records, settlements)
        disputed = disputed_outcomes(records, settlements)
        excluded = {id(records[i]) for i in disputed}
        scored = [row for row in forward if id(row) not in excluded]
        unchecked = len(forward) - len(scored)
        comparison = _grouped(scored, verified=True)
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
            verdict = _account_verdict(comparison["overall"], cash, threshold=_MIN_EDGE_N)
    return {
        **coverage,
        "date": date,
        "n_settled": len(_settled(records)),
        "n_forward": len(forward),
        "n_suspect": len(split["suspect"]),
        "n_unknown": len(split["unknown"]),
        "brier": brier_score(scored),
        "log_loss": log_loss(scored),
        "calibration_table": calibration_table(scored),
        "edge_vs_book": comparison,
        "verdict": verdict,
    }
