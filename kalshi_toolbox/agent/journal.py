"""Decision journal — records the agent's predictions and measures realized edge.

Each trade the agent makes appends a record with its *prediction* (est_prob,
edge, rationale). When the underlying market settles, `settle` attaches an
`outcome` ({won, pnl}). `summarize_journal` then computes realized win-rate,
P&L, and per-category performance — turning 'profitable' into a measurement.

Stored as local JSONL. New intents append under lock, then acknowledgements and
reconciliation use atomic replacement. Never commit runtime evidence.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from kalshi_toolbox.agent import request_index
from kalshi_toolbox.risk.risk_governor import runtime_file
from kalshi_toolbox.utils.order_evidence import direction, requested_direction
from kalshi_toolbox.utils.records import (
    RecordError, append_locked, read_records, replace_records, writer_lock,
)
from kalshi_toolbox.utils.strict_json import successful_reply

DEFAULT_JOURNAL_PATH = "data/runtime/decision_journal.jsonl"
SUBMISSION_ROUTES = ("python", "cli", "mcp", "simulation")


def compatible_with_account(record: dict) -> bool:
    """Require consistent evidence before using a local decision on an account.

    A decision records the requested side and action. Any additional direction
    fields must corroborate the request. Exchange exports have separate rules.
    Older records omit the route and HTTP metadata. When present, an adapter's
    read (200) or creation (201) metadata cannot indicate failure.
    """
    route = record.get("submission_route")
    if route is not None and (route not in SUBMISSION_ROUTES or route == "simulation"):
        return False
    ticker = record.get("ticker")
    if record.get("market_ticker", ticker) != ticker:
        return False
    if not (
        successful_reply(record, expected_status=200)
        or successful_reply(record, expected_status=201)
    ):
        return False
    # Some older pending markers lack a side. Keep the pending hold visible.
    # A terminal receipt still requires the complete request to resolve it.
    if is_pending(record) and "book_side" not in record and "outcome_side" not in record:
        return True
    try:
        return direction(record) == requested_direction(record)
    except (TypeError, ValueError):
        return False


def _count(raw) -> float | int:
    """Kalshi counts can be fractional; keep an integral value an int."""
    x = float(raw)
    return int(x) if x == int(x) else x


def make_decision_record(
    ticker: str,
    side: str,
    count: int,
    price: float,
    est_prob: Optional[float] = None,
    edge: Optional[float] = None,
    rationale: str = "",
    category: str = "",
    strategy: str = "unspecified",
    order_id: Optional[str] = None,
    ts: Optional[str] = None,
    action: str = "buy",
    method: Optional[str] = None,
    policy_note: Optional[Dict[str, Any]] = None,
    submission_route: Optional[str] = None,
) -> Dict[str, Any]:
    """Build one journal record. ``outcome`` is None until the market settles.

    ``submission_route`` identifies the local tool path. It makes no assertion
    about the human or model that initiated the request.
    ``method`` (e.g. ``"manual"`` | ``"workflow"``) is an OPTIONAL tag for which
    research approach produced the trade, so the learnings system can later learn
    which one actually pays. ``policy_note`` is an OPTIONAL durable record of any
    Edge Policy interaction (an overridden block, or an applied haircut) so the
    audit trail reflects it — not just the ephemeral tool response. Both are
    backward-compatible: when omitted the key is simply absent, so existing
    records and callers are unaffected.
    """
    record = {
        "ts": ts or datetime.now(timezone.utc).isoformat(),
        "strategy": strategy,
        "ticker": ticker,
        "side": side,
        "action": action,
        "count": _count(count),
        "price": float(price),
        "est_prob": est_prob,
        "edge": edge,
        "rationale": rationale,
        "category": category,
        "order_id": order_id,
        "outcome": None,
    }
    if method is not None:
        record["method"] = method
    if submission_route is not None:
        if submission_route not in SUBMISSION_ROUTES:
            raise ValueError("invalid submission route")
        record["submission_route"] = submission_route
    if policy_note is not None:
        record["policy_note"] = policy_note
    return record


def mark_outcome_unknown(record: Dict[str, Any], client_order_id: str) -> Dict[str, Any]:
    """Tag a record whose order POST outcome is unknown: it may or may not be live.

    ``outcome`` stays None (it holds the settlement result); ``status`` "pending"
    keeps every reader from settling or counting it until it is resolved.
    """
    record.update(status="pending", order_outcome="outcome_unknown",
                  client_order_id=client_order_id)
    return record


def is_pending(record: Dict[str, Any]) -> bool:
    """True for a record whose order may never have reached the book."""
    return record.get("status") == "pending"


def is_rejection(record: dict) -> bool:
    """A definitively refused request has no order or execution to match."""
    request = record.get("client_order_id")
    return (
        record.get("status") == "rejected" and record.get("order_outcome") == "rejected"
        and record.get("voided") is True and record.get("order_id") is None
        and record.get("outcome") is None and record.get("terminal_receipt") is None
        and isinstance(request, str) and bool(request) and request.isprintable()
        and not any(ch.isspace() for ch in request)
    )


def append_decision(record: Dict[str, Any], path: str = DEFAULT_JOURNAL_PATH) -> None:
    p = runtime_file(DEFAULT_JOURNAL_PATH, path)
    if "request_index" in record:
        raise RecordError("Only a guarded reservation can issue an indexed request")
    with writer_lock(p):
        request_index.verify(p, [*read_records(p), record])
        append_locked(p, [record])


def write_journal(records: List[Dict[str, Any]], path: str = DEFAULT_JOURNAL_PATH, *,
                  expected: list[dict] | None = None) -> None:
    """Rewrite the whole journal file from ``records`` (one JSON object per line).

    Used by the learnings reconciliation step to persist filled ``outcome``
    fields back onto existing entries. Writes atomically via a temp file + rename
    so a crash mid-write can't truncate the journal. For reconciliation, pass
    the original rows as expected to detect concurrent edits and damaged data.
    """
    p = runtime_file(DEFAULT_JOURNAL_PATH, path)
    # Refuse both a damaged source and a rewrite that drops a saved request.
    # The conditional replace also checks the source again under the writer lock.
    unchanged = request_index.watch_pair(p)
    before = read_records(p) if expected is None else expected
    request_index.verify(p, before)
    request_index.verify(p, records)
    request_index.verify_reconciliation(before, records)
    replace_records(p, records, expected=before, unchanged=unchanged)


def load_journal(path: str = DEFAULT_JOURNAL_PATH, *, strict: bool = False) -> List[Dict[str, Any]]:
    """Use strict reads for decisions or reports. Recovery can inspect a damaged copy."""
    p = runtime_file(DEFAULT_JOURNAL_PATH, path)
    if not strict:
        return read_records(p, strict=False)
    unchanged = request_index.watch_pair(p)
    rows = read_records(p)
    request_index.verify(p, rows)
    if not unchanged():
        raise RecordError("Records changed during review. Check a stable copy.")
    return rows


def reconcile_fills(
    records: List[Dict[str, Any]],
    fills: List[Dict[str, Any]] | None,
    resting_order_ids: set,
    *,
    terminal_orders: list[dict] | None = None,
) -> tuple:
    """Apply unique terminal order evidence without inferring a cancellation.

    Supply terminal_orders from the exchange. The old three-argument form now
    preserves the journal. Fills alone cannot prove an order stopped resting.
    Pass fills=None for a terminal-order-only review or a complete list with
    fill IDs, order IDs, market, direction and quantity for an additional check.
    An explicit empty list contradicts a positive terminal quantity.
    """
    from kalshi_toolbox.agent.fill_review import review_orders

    updated, changes, _ = review_orders(records, fills, resting_order_ids, terminal_orders or [])
    return updated, changes


def summarize_journal(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate realized performance. Unsettled records (outcome is None) count
    toward `total` but are excluded from win-rate / P&L."""
    total = len(records)
    settled = [r for r in records if r.get("outcome")]
    wins = sum(1 for r in settled if r["outcome"].get("won"))
    pnl = sum(float(r["outcome"].get("pnl", 0.0)) for r in settled)

    by_category: Dict[str, Dict[str, Any]] = {}
    for r in records:
        cat = r.get("category") or "unknown"
        c = by_category.setdefault(cat, {"total": 0, "settled": 0, "wins": 0, "pnl": 0.0})
        c["total"] += 1
        if r.get("outcome"):
            c["settled"] += 1
            c["wins"] += 1 if r["outcome"].get("won") else 0
            c["pnl"] += float(r["outcome"].get("pnl", 0.0))

    return {
        "total": total,
        "settled": len(settled),
        "wins": wins,
        "pnl": pnl,
        "win_rate": (wins / len(settled)) if settled else None,
        "by_category": by_category,
    }
