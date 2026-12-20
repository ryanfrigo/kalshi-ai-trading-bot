"""Resolve journal records whose order POST outcome was unknown (status "pending").

READ-ONLY against Kalshi: only GET order lookups, never a place/cancel/amend.
Each pending record is looked up by client_order_id (the exit path's paged lookup:
ticker orders, then archived orders). The lookup either proves what happened or the
record stays pending; nothing is guessed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
import math
import re
from typing import Any, Dict, List, Tuple

from kalshi_toolbox.agent.journal import is_pending
from kalshi_toolbox.agent.journal_store import updated_rows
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


def _money(value: object) -> Fraction:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,12})?", value):
        raise ValueError("Invalid order amount")
    return Fraction(value)


def _checked_terminal_price(rec: dict, found: dict, intended: int, units: int) -> float:
    """Check V2 request terms and any partial acknowledgment against terminal evidence."""
    side, action = rec["side"], rec["action"]
    if order_outcome(found) != order_outcome({"side": side, "action": action}):
        raise ValueError("Invalid order direction")
    if not isinstance(found.get("remaining_count_fp"), str) or not isinstance(
        found.get("initial_count_fp"), str
    ):
        raise ValueError("Missing order counts")
    for key in ("initial_count_fp", "initial_count"):
        if key in found and hundredths(found[key]) != intended:
            raise ValueError("Changed order size")
    if type(rec.get("limit_price")) not in (float, int) or rec.get("price") != rec["limit_price"]:
        raise ValueError("Invalid original limit")
    limit = Fraction(str(rec["limit_price"]))
    yes, no = _money(found.get("yes_price_dollars")), _money(found.get("no_price_dollars"))
    if not 0 < limit < 1 or yes + no != 1 or (yes if side == "yes" else no) != limit:
        raise ValueError("Different limit price")
    def valid_price(price):
        return 0 < price < 1 and (price <= limit if action == "buy" else price >= limit)

    prior = Fraction(0)
    filled = 0
    if rec.get("order_outcome") != "outcome_unknown" or "acknowledged_order_id" in rec:
        if found["order_id"] != rec.get("acknowledged_order_id"):
            raise ValueError("Different exchange order")
        filled = hundredths(rec.get("acknowledged_fill_count"))
        remaining = hundredths(rec.get("acknowledged_remaining_count"))
        state = "partial_resting" if filled else "resting"
        if (
            rec.get("order_outcome") != state or not remaining
            or filled + remaining != intended or filled > units
        ):
            raise ValueError("Inconsistent acknowledgment")
        if filled:
            average = _money(rec.get("acknowledged_average_price"))
            if not valid_price(average):
                raise ValueError("Invalid first fill")
            prior = average * filled / 100
        elif rec.get("acknowledged_average_price") is not None:
            raise ValueError("Unexpected first fill price")
    cost = _money(found.get("taker_fill_cost_dollars")) + _money(found.get("maker_fill_cost_dollars"))
    if not units:
        if cost:
            raise ValueError("Nonzero cost on an empty order")
        return 0.0
    if units == filled:
        if cost != prior:
            raise ValueError("Fill cost changed without a new fill")
    elif not valid_price((cost - prior) * 100 / (units - filled)):
        raise ValueError("Additional fills contradict the limit")
    return float(cost * 100 / units)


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
        strict = (
            "limit_price" in rec or "acknowledged_order_id" in rec
            or rec.get("order_outcome") in ("resting", "partial_resting")
        )
        checked = _checked_terminal_price(rec, found, intended, units) if strict else None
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
    price = checked if checked is not None else _avg_fill_price(found, count)
    source = "order_cost_estimate" if strict else "fill_cost"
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
    if strict:
        out["execution_evidence"] = "terminal_v2"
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
    order_claims = defaultdict(set)
    for i, rec in enumerate(records):
        for field in ("order_id", "acknowledged_order_id"):
            if valid_order_id(rec.get(field)):
                order_claims[rec[field]].add(i)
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
            order_claims[found["order_id"]].add(i)

    # Defer assignment until every local claim has been checked. A conflict
    # discovered on a later row must also block the earlier row.
    for i, rec in enumerate(records):
        match = matches.get(i)
        if not match or order_claims[match["order_id"]] != {i}:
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
    return updated_rows(records, out), changes
