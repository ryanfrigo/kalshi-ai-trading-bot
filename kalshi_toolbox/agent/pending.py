"""Resolve journal records whose order POST outcome was unknown (status "pending").

READ-ONLY against Kalshi: only GET order lookups, never a place/cancel/amend.
Each pending record is looked up by client_order_id (the exit path's paged lookup:
ticker orders, then archived orders). The lookup either proves what happened or the
record stays pending; nothing is guessed.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Tuple

from kalshi_toolbox.agent.journal import compatible_with_account, is_pending
from kalshi_toolbox.agent.order_terms import apply_terminal
from kalshi_toolbox.utils.order_evidence import find_order_by_request, identifier, require_primary


def apply_receipt(rec: Dict[str, Any], found: Any) -> Tuple[Dict[str, Any], str]:
    """Check an already unique receipt. Callers must first verify one-to-one claims."""
    if (
        not is_pending(rec)
        or rec.get("voided")
        or not isinstance(found, dict)
        or not compatible_with_account(rec)
    ):
        return rec, ""
    if rec.get("outcome") is not None:
        return rec, ""
    try:
        out, filled = apply_terminal(rec, found, pending=True)
    except (KeyError, TypeError, ValueError, ArithmeticError, OSError):
        return rec, ""
    if not filled:
        return out, f"voided ({found['status']})"
    return out, f"filled {out['count']} (order {out['order_id']})"


def check_resting_claims(original: list, proposed: list, changes: list, resting: list):
    """Revert any proposed resolution contradicted by the subsequent open book."""
    active_orders = {identifier(r["order_id"]) for r in resting}
    active_requests = {
        identifier(r["client_order_id"]) for r in resting if r.get("client_order_id") not in (None, "")
    }
    blocked = set()
    skipped = []
    journal = list(proposed)
    for i, (old, new) in enumerate(zip(original, proposed, strict=True)):
        oid = new.get("order_id")
        request = new.get("client_order_id")
        if request in active_requests and oid:
            active_orders.add(oid)
        if is_pending(old) and not is_pending(new) and oid in active_orders:
            journal[i] = old
            blocked.add(request)
            skipped.append({"ticker": old.get("ticker"), "order_id": oid})
    return journal, [c for c in changes if c["client_order_id"] not in blocked], active_orders, skipped


async def resolve_pending(
    records: List[Dict[str, Any]], kalshi_client: Any
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return a new journal and changes. Ambiguous requests stay pending.

    Collect candidates before applying any. Two requests could otherwise
    claim the same order in the same pass, including across the archive.
    """
    requests = Counter(
        r["client_order_id"] for r in records if isinstance(r.get("client_order_id"), str)
    )
    orders = Counter(r["order_id"] for r in records if isinstance(r.get("order_id"), str))
    candidates = {}
    for i, rec in enumerate(records):
        if not is_pending(rec) or rec.get("voided") or not compatible_with_account(rec):
            continue
        try:
            coid = identifier(rec.get("client_order_id"))
            ticker = identifier(rec.get("ticker"))
            require_primary(rec)
            if requests[coid] != 1:
                continue
            found = await find_order_by_request(coid, ticker, kalshi_client)
            if found is None:
                continue
            oid = identifier(found.get("order_id"))
        except Exception:
            continue
        if rec.get("order_id") != oid:
            orders[oid] += 1
        candidates[i] = (found, oid)

    out = list(records)
    changes: List[Dict[str, Any]] = []
    for i, (found, oid) in candidates.items():
        if orders[oid] != 1:
            continue
        rec = records[i]
        out[i], change = apply_receipt(rec, found)
        if change:
            changes.append(
                {
                    "ticker": rec["ticker"],
                    "client_order_id": rec["client_order_id"],
                    "change": change,
                }
            )
    return out, changes
