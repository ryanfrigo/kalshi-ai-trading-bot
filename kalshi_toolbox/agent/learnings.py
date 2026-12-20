"""Learnings system — turns measured outcomes into evidenced, evolving strategy.

This module is the missing link between the decision journal (my *predictions*:
est_prob, edge, side) and Kalshi's authoritative settlements (the *reality*). It:

  1. ``reconcile_outcomes`` — joins settlements back into journal entries, filling
     each trade's ``outcome = {won, pnl}`` from *my* journaled side + the
     settlement result. Idempotent: already-reconciled entries are left alone.
  2. ``calibration_table`` — buckets my settled trades by ``est_prob`` and shows
     predicted vs. actual win-rate. Answers "when I say 97%, do ~97% win?".
  3. ``edge_breakdown`` — per-category / per-side (/ per-method, if present)
     realized performance: n, win-rate, P&L, edge-at-entry vs. realized edge.
  4. ``flag_rules`` — a deterministic rule pass over those tables that emits
     *candidate* learnings (regressions I'd miss eyeballing numbers). Every flag
     is status='candidate' until a human confirms it — a safety net, not a
     decision-maker.
  5. ``append_learnings`` / ``load_learnings`` — the append-only audit trail at
     ``data/runtime/learnings.jsonl``, deduped by (kind, claim).

Design contract: the calculation functions (reconcile/calibration/edge/flag) are
PURE — no ``datetime.now``, no file IO. ``date`` is passed into ``flag_rules`` so
the output is deterministic and unit-testable. IO lives only in the
load/append/CLI layer.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

from kalshi_toolbox.agent.journal import compatible_with_account, is_pending
from kalshi_toolbox.agent.order_terms import verify_saved_terms
from kalshi_toolbox.agent.settle import settlement_pnl, verify_settlement_scope
from kalshi_toolbox.agent.settlement_math import estimated_cost, split_cash
from kalshi_toolbox.agent.submissions import unresolved, validate_claims

from kalshi_toolbox.risk.risk_governor import runtime_file
from kalshi_toolbox.utils.balances import fixed_count
from kalshi_toolbox.utils.exposure import check_market_spelling
from kalshi_toolbox.utils.order_evidence import identifier, require_primary
from kalshi_toolbox.utils.records import (
    RecordError, append_locked, read_records, same_records, writer_lock,
)
from kalshi_toolbox.utils.strict_json import loads

DEFAULT_LEARNINGS_PATH = "data/runtime/learnings.jsonl"

# Calibration bucket edges. A record with est_prob p lands in the bucket whose
# half-open range [lo, hi) contains p; the final bucket is closed [.., 1.0] so a
# perfect 1.0 prediction is not dropped.
DEFAULT_CALIBRATION_EDGES: Tuple[float, ...] = (0.5, 0.85, 0.9, 0.95, 0.99, 1.0)

# Sample-size thresholds for both confidence scaling and the n>=5 emit gate.
_MIN_N = 5
_HIGH_N = 15


# ---------------------------------------------------------------------------
# 1. Reconciliation — join settlements back into the journal
# ---------------------------------------------------------------------------

def _index_settlements(settlements: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Index settlement records by ticker.

    Accepts either *raw* Kalshi settlement rows (with ``yes_count_fp`` etc.) or
    rows already passed through ``settlement_pnl`` (with ``result``/``pnl``).
    Raw rows are normalized via ``settlement_pnl`` so callers can hand us either
    shape. Conflicting positions cannot be attributed by input order.
    """
    out: Dict[str, Dict[str, Any]] = {}
    spellings: dict[str, str] = {}
    for s in settlements:
        if s is None:
            continue
        verify_settlement_scope(s)
        # Already-normalized rows carry a "result" key; raw rows do not.
        norm = s if "result" in s else settlement_pnl(s)
        if not norm:
            continue
        try:
            ticker = check_market_spelling(spellings, norm.get("ticker"))
        except ValueError:
            raise RecordError("Conflicting settlements or invalid market label") from None
        if ticker in out and not same_records([out[ticker]], [norm]):
            raise RecordError("Conflicting settlements for one market. Verify account scope.")
        out[ticker] = norm
    return out


def _pnl_from_my_side(record: Dict[str, Any], settlement: Dict[str, Any], won: bool) -> float:
    """Legacy scenario estimate. Side alone cannot establish realized dollars.

    An opposing-side reconstruction assumes a hold to expiry without fees.
    Reconciliation uses _allocate_position exclusively.
    """
    if settlement.get("held_side") == record.get("side"):
        try:
            return round(float(settlement.get("pnl") or 0.0), 4)
        except (TypeError, ValueError):
            return 0.0
    # Reconstruct from the journal: my entry price and size.
    try:
        count = float(record.get("count") or 0)
        price = float(record.get("price") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    cost = price * count
    revenue = float(count) if won else 0.0
    return round(revenue - cost, 4)


def _journal_groups(
    rows: list[dict], settlements: dict[str, dict]
) -> tuple[dict[str, list[dict]], set[str]]:
    """Set aside only proven zero fills. A conflicting claim blocks its market.

    Count order and request IDs across the entire journal before filtering. A
    duplicate can be on a different market or on a supposedly rejected order.
    """
    orders = Counter(r["order_id"] for r in rows if isinstance(r.get("order_id"), str))
    requests = Counter(r["client_order_id"] for r in rows
                       if isinstance(r.get("client_order_id"), str))
    groups = defaultdict(list)
    blocked = set()
    for row in rows:
        try:
            ticker = identifier(row.get("ticker"))
        except ValueError:
            raise RecordError("Cannot determine the journal market. Check the original record.") from None
        alias = row.get("market_ticker", ticker)
        if alias != ticker:
            blocked.add(ticker)
            if isinstance(alias, str):
                blocked.add(alias)
            continue
        try:
            require_primary(row)
            if (unresolved(row) or not compatible_with_account(row)
                    or ("client_order_id" in row and requests[identifier(row["client_order_id"])] != 1)
                    or (row.get("order_id") is not None and orders[identifier(row["order_id"])] != 1)):
                blocked.add(ticker)
                continue
            if row.get("voided") is True:
                # Reuse the journal receipt and definitive rejection checks.
                validate_claims([row], allow_open=False)
                continue
        except (KeyError, TypeError, ArithmeticError, ValueError, OSError):
            blocked.add(ticker)
            continue
        groups[ticker].append(row)
    # A second spelling can hide an outstanding claim or make a payment
    # appear unrelated. Block both names, without combining their orders.
    spellings: dict[str, str] = {}
    for label in groups.keys() | blocked | settlements.keys():
        prior = spellings.setdefault(label.upper(), label)
        if prior != label:
            blocked.update((prior, label))
    return groups, blocked


def _allocate_position(records: list[dict], settlement: dict) -> dict[str, float]:
    """Split one settlement only when journal buys explain its size and cost.

    The exchange reports position-level dollars. Attribute entry cost to each
    distinct buy and split net proceeds by quantity. Per-order fees are
    estimates. A discrepancy leaves the position for separate review.
    """
    try:
        lots = {}
        for row in records:
            oid = identifier(row["order_id"])
            if (row.get("outcome") is not None or row.get("action") != "buy"
                    or row["side"] != settlement["held_side"]):
                return {}
            cost = verify_saved_terms(row)
            qty = Fraction(fixed_count(str(row["count"])))
            if qty <= 0:
                return {}
            lots[oid] = (qty, estimated_cost(row, qty) if cost is None else cost)
        return split_cash(settlement, lots)
    except (KeyError, TypeError, ArithmeticError, ValueError, OSError):
        return {}


def reconcile_outcomes(
    journal_records: List[Dict[str, Any]],
    settlements: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    """Fill each matching journal entry's ``outcome`` from settlements.

    Validate every buy against the settlement, even if just one order was
    journaled. The account may contain other activity on the same market.
    Idempotent: records that already have a non-null
    ``outcome`` are passed through untouched. Records are NOT mutated in place —
    a shallow copy is returned for any record that changes.

    Returns ``(updated_records, newly_reconciled_count)``. ``updated_records`` is
    parallel to the input (same order, same length).
    """
    index = _index_settlements(settlements)
    groups, blocked = _journal_groups(journal_records, index)
    allocations = {
        ticker: _allocate_position(records, index[ticker])
        for ticker, records in groups.items()
        if ticker in index and ticker not in blocked
    }
    out: List[Dict[str, Any]] = []
    newly = 0
    for rec in journal_records:
        if rec.get("outcome") is not None:
            if not isinstance(rec["outcome"], dict) or not rec["outcome"]:
                raise RecordError("Invalid saved journal outcome. Check the original record.")
            # Idempotent skip — except for one add-only enrichment: older
            # outcomes were persisted before settled_time existed. Attach the
            # authoritative resolution timing (missing field only) so
            # forward_only can classify legacy trades. won/pnl are immutable
            # and are never rewritten here.
            outcome = rec["outcome"]
            if rec["ticker"] not in blocked and not outcome.get("settled_time"):
                settlement = index.get(rec.get("ticker"))
                st = settlement.get("settled_time") if settlement else None
                if st:
                    enriched = dict(rec)
                    enriched["outcome"] = dict(outcome, settled_time=st)
                    out.append(enriched)
                    continue
            out.append(rec)  # already reconciled — idempotent skip
            continue
        if rec.get("voided") or is_pending(rec) or rec.get("action", "buy") != "buy":
            # Only buys can earn a prediction outcome. Exits are not new forecasts.
            out.append(rec)
            continue
        settlement = index.get(rec.get("ticker"))
        if not settlement:
            out.append(rec)  # no matching settlement yet
            continue
        parts = allocations.get(rec.get("ticker"), {})
        if not parts or rec.get("order_id") not in parts:
            out.append(rec)
            continue
        updated = dict(rec)
        updated["outcome"] = {
            "won": rec["side"] == settlement["result"],
            "pnl": parts[rec["order_id"]],
            "pnl_source": "allocated_settlement" if len(parts) > 1 else "position_match",
            "settled_time": settlement.get("settled_time"),
        }
        out.append(updated)
        newly += 1
    return out, newly


def unassigned_settlements(reconciled: list[dict], settlements: list[dict]) -> int:
    """Count binary markets with conflicting claims or an unmatched journal buy.

    Settlement-only markets without an attempted journal entry are normal on
    a shared account. These are excluded from this diagnostic.
    """
    index = _index_settlements(settlements)
    groups, blocked = _journal_groups(reconciled, index)
    return sum(
        1 for ticker, settlement in index.items()
        if settlement.get("result") in ("yes", "no")
        and (ticker in blocked or any(
            r.get("action") != "sell" and not r.get("outcome") for r in groups.get(ticker, ())
        ))
    )


# ---------------------------------------------------------------------------
# 2. Calibration table — predicted vs. actual win-rate by est_prob bucket
# ---------------------------------------------------------------------------

def _bucket_label(lo: float, hi: float) -> str:
    return f"[{lo:.2f},{hi:.2f}]"


def calibration_table(
    records: List[Dict[str, Any]],
    edges: Tuple[float, ...] = DEFAULT_CALIBRATION_EDGES,
) -> List[Dict[str, Any]]:
    """Bucket settled records by ``est_prob`` and compare predicted vs. actual.

    Only settled records (``outcome`` filled) with a non-None ``est_prob`` are
    counted. Each returned bucket: ``{bucket, lo, hi, n, predicted, actual}``
    where ``predicted`` is the mean est_prob in the bucket and ``actual`` is the
    realized win-rate. Empty buckets are omitted. Pure / deterministic.
    """
    settled = [
        r for r in records
        if r.get("outcome") and r.get("est_prob") is not None
    ]
    buckets: List[Dict[str, Any]] = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        is_last = i == len(edges) - 2
        members = [
            r for r in settled
            if lo <= float(r["est_prob"]) < hi
            or (is_last and float(r["est_prob"]) == hi)
        ]
        if not members:
            continue
        n = len(members)
        predicted = sum(float(r["est_prob"]) for r in members) / n
        wins = sum(1 for r in members if r["outcome"].get("won"))
        buckets.append({
            "bucket": _bucket_label(lo, hi),
            "lo": lo,
            "hi": hi,
            "n": n,
            "predicted": round(predicted, 4),
            "actual": round(wins / n, 4),
        })
    return buckets


# ---------------------------------------------------------------------------
# 3. Edge breakdown — realized performance per category / side / method
# ---------------------------------------------------------------------------

def _empty_bucket() -> Dict[str, Any]:
    return {"n": 0, "wins": 0, "pnl": 0.0, "_edge_sum": 0.0, "_edge_n": 0}


def _finalize_bucket(b: Dict[str, Any]) -> Dict[str, Any]:
    """Turn an accumulator into the public per-group record."""
    n = b["n"]
    avg_entry_edge = (b["_edge_sum"] / b["_edge_n"]) if b["_edge_n"] else None
    # Realized edge = realized win-rate minus the price paid (implied prob).
    # We approximate "price paid" via avg_entry_edge: edge-at-entry was
    # est_prob - price, so realized_edge = actual_win_rate - (predicted - edge)
    # collapses to (actual_win_rate - mean_price). We expose realized_edge as
    # realized win-rate minus mean implied probability when we can derive it,
    # else None. Here we report realized_edge as win_rate - mean_price.
    win_rate = (b["wins"] / n) if n else None
    realized_edge = None
    if n and b.get("_price_n"):
        mean_price = b["_price_sum"] / b["_price_n"]
        realized_edge = round(win_rate - mean_price, 4)
    return {
        "n": n,
        "win_rate": round(win_rate, 4) if win_rate is not None else None,
        "pnl": round(b["pnl"], 4),
        "avg_entry_edge": round(avg_entry_edge, 4) if avg_entry_edge is not None else None,
        "realized_edge": realized_edge,
    }


def _accumulate(buckets: Dict[str, Dict[str, Any]], key: str, rec: Dict[str, Any]) -> None:
    b = buckets.setdefault(key, _empty_bucket())
    b.setdefault("_price_sum", 0.0)
    b.setdefault("_price_n", 0)
    b["n"] += 1
    b["wins"] += 1 if rec["outcome"].get("won") else 0
    b["pnl"] += float(rec["outcome"].get("pnl", 0.0))
    edge = rec.get("edge")
    if edge is not None:
        b["_edge_sum"] += float(edge)
        b["_edge_n"] += 1
    price = rec.get("price")
    if price is not None:
        b["_price_sum"] += float(price)
        b["_price_n"] += 1


def edge_breakdown(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Realized performance grouped by category, side, and (if present) method.

    Only settled records (``outcome`` filled) contribute. Returns
    ``{"by_category": {...}, "by_side": {...}, "by_method": {...}}`` where each
    inner value maps a group label to ``{n, win_rate, pnl, avg_entry_edge,
    realized_edge}``. ``by_method`` is empty when no record carries a ``method``
    field — its absence is tolerated, never an error. Pure / deterministic.
    """
    settled = [r for r in records if r.get("outcome")]
    by_category: Dict[str, Dict[str, Any]] = {}
    by_side: Dict[str, Dict[str, Any]] = {}
    by_method: Dict[str, Dict[str, Any]] = {}

    for r in settled:
        _accumulate(by_category, r.get("category") or "unknown", r)
        _accumulate(by_side, r.get("side") or "unknown", r)
        method = r.get("method")
        if method:
            _accumulate(by_method, method, r)

    return {
        "by_category": {k: _finalize_bucket(v) for k, v in by_category.items()},
        "by_side": {k: _finalize_bucket(v) for k, v in by_side.items()},
        "by_method": {k: _finalize_bucket(v) for k, v in by_method.items()},
    }


# ---------------------------------------------------------------------------
# 4. Flag rules — emit candidate learnings from the tables
# ---------------------------------------------------------------------------

def _confidence(n: int) -> str:
    """low (n<5 — shouldn't emit), med (5<=n<15), high (n>=15)."""
    if n < _MIN_N:
        return "low"
    if n < _HIGH_N:
        return "med"
    return "high"


def flag_rules(
    calibration: List[Dict[str, Any]],
    edges: Dict[str, Dict[str, Any]],
    date: str,
) -> List[Dict[str, Any]]:
    """Derive candidate learnings from calibration + edge tables. PURE.

    ``date`` MUST be passed in (the CLI passes today's date string) — this
    function never calls ``datetime.now`` so its output stays deterministic.

    Rules:
      (a) STOP-candidate: a category or side group with n>=5 and realized
          pnl < 0 → "stop / re-examine; it's losing money".
      (b) overconfidence-candidate: a calibration bucket with n>=5 where the
          actual win-rate is >=10 percentage points below the predicted prob
          → "I'm overconfident in this band; haircut est_prob".

    Each candidate:
      ``{date, kind, claim, evidence:{metric,n,value}, confidence, status, supersedes}``
    with ``status='candidate'`` and ``supersedes=None``.
    """
    out: List[Dict[str, Any]] = []

    # (a) Losing groups → STOP-candidate. Categories and sides.
    for dimension, table in (("category", edges.get("by_category", {})),
                             ("side", edges.get("by_side", {})),
                             ("method", edges.get("by_method", {}))):
        for label, stats in table.items():
            n = stats.get("n", 0)
            pnl = stats.get("pnl", 0.0)
            if n >= _MIN_N and pnl < 0:
                out.append({
                    "date": date,
                    "kind": "stop",
                    "claim": (
                        f"{dimension}={label} is losing money "
                        f"(realized pnl ${pnl:.2f} over {n} settled trades) "
                        f"— stop or re-examine entries here"
                    ),
                    "evidence": {"metric": f"{dimension}.pnl", "n": n, "value": round(pnl, 4)},
                    "confidence": _confidence(n),
                    "status": "candidate",
                    "supersedes": None,
                })

    # (b) Overconfident calibration buckets → overconfidence-candidate.
    for b in calibration:
        n = b.get("n", 0)
        predicted = b.get("predicted")
        actual = b.get("actual")
        if n < _MIN_N or predicted is None or actual is None:
            continue
        gap = predicted - actual  # positive => actual below predicted
        if gap >= 0.10:
            out.append({
                "date": date,
                "kind": "overconfidence",
                "claim": (
                    f"est_prob bucket {b.get('bucket')} is overconfident: "
                    f"predicted {predicted:.0%} but only {actual:.0%} won "
                    f"({n} settled) — haircut est_prob in this band"
                ),
                "evidence": {
                    "metric": f"calibration.{b.get('bucket')}.gap",
                    "n": n,
                    "value": round(gap, 4),
                },
                "confidence": _confidence(n),
                "status": "candidate",
                "supersedes": None,
            })

    return out


# ---------------------------------------------------------------------------
# 5. Learnings store — append-only audit trail (IO layer)
# ---------------------------------------------------------------------------

def _dedup_key(rec: dict) -> tuple[str, str]:
    if isinstance(rec, dict):
        kind, claim = rec.get("kind"), rec.get("claim")
        if isinstance(kind, str) and kind.strip() and isinstance(claim, str) and claim.strip():
            return kind, claim
    raise RecordError("Invalid learning. Preserve the records and review a copy.")


def _read_learnings(path: Path, strict: bool) -> list[dict]:
    rows = read_records(path, strict=strict)
    if strict and len({_dedup_key(row) for row in rows}) != len(rows):
        raise RecordError("Duplicate learning. Review the original records.")
    return rows


def load_learnings(path: str = DEFAULT_LEARNINGS_PATH, *, strict: bool = False) -> list[dict]:
    """Use strict reads for decisions. Allow partial recovery only for inspection."""
    return _read_learnings(runtime_file(DEFAULT_LEARNINGS_PATH, path), strict)


def pending_learnings(candidates: list[dict], previous: list[dict]) -> list[dict]:
    """Validate the whole batch and show each new claim only once."""
    known = {_dedup_key(row) for row in previous}
    new = []
    for row in candidates:
        key = _dedup_key(row)
        if key not in known:
            known.add(key)
            new.append(row)
    try:
        # Prevent a malformed candidate from making the next strict read fail.
        encoded = json.dumps(candidates, allow_nan=False)
        if loads(encoded, exact_numbers=True) != candidates:
            raise ValueError
    except (ValueError, TypeError, RecursionError):
        raise RecordError("Invalid learning evidence. Review the candidates.") from None
    return new


def append_learnings(
    candidates: List[Dict[str, Any]],
    path: str = DEFAULT_LEARNINGS_PATH,
) -> List[Dict[str, Any]]:
    """Deduplicate and append under one private lock shared by cooperating writers."""
    p = runtime_file(DEFAULT_LEARNINGS_PATH, path)
    if not candidates:
        _read_learnings(p, strict=True)
        return []
    with writer_lock(p):
        new = pending_learnings(candidates, _read_learnings(p, strict=True))
        if new:
            append_locked(p, new)
        return new
