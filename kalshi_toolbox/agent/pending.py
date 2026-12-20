"""Resolve journal records whose order POST outcome was unknown (status "pending").

READ-ONLY against Kalshi: only GET order lookups, never a place/cancel/amend.
Each pending record is looked up by client_order_id (the exit path's paged lookup:
ticker orders, then archived orders). The lookup either proves what happened or the
record stays pending; nothing is guessed.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Dict, List, Tuple

from kalshi_toolbox.agent.journal import is_pending
from kalshi_toolbox.utils.account_pages import clean_response, hundredths
from kalshi_toolbox.utils.order_lookup import find_order_by_request, order_outcome, valid_order_id

_TERMINAL_UNFILLED = ("canceled", "expired")
_TERMINAL = ("executed",) + _TERMINAL_UNFILLED


def _avg_fill_price(order: Dict[str, Any], filled: float) -> float:
    """(taker+maker fill cost)/filled in dollars, or 0.0 to fall back to the limit price.

    taker_fill_cost_dollars / maker_fill_cost_dollars are required fixed-point dollar
    strings in Kalshi's GetOrder spec
    (https://docs.kalshi.com/api-reference/orders/get-order). If either fails to
    parse as a finite number we fall back to the limit price.
    """
    if filled <= 0:
        return 0.0  # nothing filled (the costs are "0.0000"): no average to take
    try:
        cost = float(order["taker_fill_cost_dollars"]) + float(order["maker_fill_cost_dollars"])
    except (KeyError, TypeError, ValueError):
        return 0.0
    avg = cost / filled
    return avg if math.isfinite(avg) and avg > 0 else 0.0


def _fill_units(order: Dict[str, Any]) -> int:
    """Return a confirmed quantity for the journal and the fills command."""
    if not clean_response(order) or not isinstance(order.get("fill_count_fp"), str):
        raise ValueError("Missing fill quantity")
    units = hundredths(order["fill_count_fp"])
    if "fill_count" in order and hundredths(order["fill_count"]) != units:
        raise ValueError("Conflicting fill quantities")
    if order.get("status") in _TERMINAL:
        for field in ("remaining_count_fp", "remaining_count"):
            if field in order and hundredths(order[field]) != 0:
                raise ValueError("Unexpected remaining quantity")
    return units


def _fill(order: Dict[str, Any]) -> float:
    return _fill_units(order) / 100


def _resolve_one(rec: Dict[str, Any], found: Any) -> Tuple[Dict[str, Any], str]:
    """Require a terminal response for this exact request or leave it pending."""
    if not isinstance(found, dict) or found.get("status") not in _TERMINAL:
        return rec, ""
    oid = found.get("order_id")
    if (
        not valid_order_id(oid)
        or found.get("ticker") != rec.get("ticker")
        or found.get("client_order_id") != rec.get("client_order_id")
    ):
        return rec, ""
    side, action = rec.get("side"), rec.get("action")
    if side not in ("yes", "no") or action not in ("buy", "sell"):
        return rec, ""
    if any(key in found for key in ("side", "action", "outcome_side", "book_side")):
        expected = order_outcome({"side": side, "action": action})
        if order_outcome(found) != expected or found.get("action", action) != action:
            return rec, ""
    try:
        units = _fill_units(found)
        intended = hundredths(rec.get("count"))
        if not 0 <= units <= intended or not intended:
            return rec, ""
    except ValueError:
        return rec, ""
    if not units:
        if found["status"] not in _TERMINAL_UNFILLED:
            return rec, ""
        return (
            dict(rec, voided=True, voided_reason=f"order {found['status']} with zero fills"),
            f"voided ({found['status']})",
        )
    count = units // 100 if units % 100 == 0 else units / 100
    price = _avg_fill_price(found, count)
    source = "fill_cost"
    if not price:
        field = f"{side}_price_dollars"
        quoted = found.get(field)
        source = "order_limit" if quoted is not None else "journal_limit"
        raw = quoted if quoted is not None else rec.get("price")
        if type(raw) not in (str, float, int):
            return rec, ""
        try:
            price = float(raw)
        except (ValueError, OverflowError):
            return rec, ""
    if not 0 < price < 1:
        return rec, ""
    out = {k: v for k, v in rec.items() if k not in ("status", "order_outcome")}
    out.update(order_id=oid, count=count, price=price, price_source=source)
    if units != intended:
        out["original_count"] = rec["count"]
    return out, f"filled {count} (order {oid})"


async def resolve_pending(
    records: List[Dict[str, Any]], kalshi_client: Any
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Resolve pending records; returns ``(updated_records, changes)`` like reconcile_fills.

    Records are not mutated in place. A failed read or a page cap leaves the record
    pending. Persist with ``write_journal`` only when ``changes`` is non-empty.
    """
    out: List[Dict[str, Any]] = []
    changes: List[Dict[str, Any]] = []
    claims = Counter(
        r["client_order_id"] for r in records if valid_order_id(r.get("client_order_id"))
    )
    order_claims = Counter(r["order_id"] for r in records if valid_order_id(r.get("order_id")))
    matches = {}
    for i, rec in enumerate(records):
        coid = rec.get("client_order_id")
        if (
            not is_pending(rec)
            or rec.get("voided")
            or not valid_order_id(coid)
            or claims[coid] != 1
            or rec.get("order_id") is not None
        ):
            continue
        try:
            found = await find_order_by_request(coid, rec["ticker"], kalshi_client)
        except Exception:
            continue
        if valid_order_id(found.get("order_id")):
            matches[i] = found
            order_claims[found["order_id"]] += 1

    # Defer assignment until every local claim has been checked. A conflict
    # discovered on a later row must also block the earlier row.
    for i, rec in enumerate(records):
        match = matches.get(i)
        if not match or order_claims[match["order_id"]] != 1:
            out.append(rec)
            continue
        updated, change = _resolve_one(rec, match)
        out.append(updated)
        if change:
            changes.append(
                {
                    "ticker": rec["ticker"],
                    "client_order_id": rec["client_order_id"],
                    "change": change,
                }
            )
    return out, changes
