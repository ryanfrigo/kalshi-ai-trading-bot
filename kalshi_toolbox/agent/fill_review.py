"""Review terminal orders without inferring fills from a missing page or an empty book."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal

from kalshi_toolbox.agent.fill_terms import check_execution, read_fill
from kalshi_toolbox.agent.journal import compatible_with_account, is_pending
from kalshi_toolbox.agent.order_terms import apply_terminal
from kalshi_toolbox.utils.order_evidence import (
    identifier,
    require_primary,
    verify_identity,
)
from kalshi_toolbox.utils.records import same_records


def _claims(rows: list[dict], key: str) -> Counter:
    return Counter(r[key] for r in rows if isinstance(r.get(key), str) and r[key])


def eligible_orders(records: list[dict], resting: set) -> list[dict]:
    """Exclude unresolved, inactive and competing claims before looking up IDs."""
    orders = _claims(records, "order_id")
    requests = _claims(records, "client_order_id")
    result = []
    for rec in records:
        try:
            oid = identifier(rec.get("order_id"))
            require_primary(rec)
            if "client_order_id" in rec and requests[identifier(rec["client_order_id"])] != 1:
                continue
        except (ValueError, TypeError):
            continue
        if (
            orders[oid] == 1
            and oid not in resting
            and compatible_with_account(rec)
            and not is_pending(rec)
            and rec.get("status") != "rejected"
            and rec.get("order_outcome") not in ("outcome_unknown", "rejected")
            and rec.get("outcome") is None
            and rec.get("voided", False) is False
        ):
            result.append(rec)
    return result


def _by_id(rows: list[dict], key: str, claims: dict) -> tuple[dict, set]:
    """Match exact IDs. Repeated identical records count once, differing copies conflict."""
    unique: dict[str, dict] = {}
    blocked: set[str] = set()
    disputed_aliases: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected an evidence record")
        k = identifier(row[key])
        oid = identifier(row["order_id"])
        if key == "fill_id" and row.get("trade_id", k) != k:
            # A disputed alias can name an execution on a different order,
            # including one later in the export. Resolve both before grouping.
            blocked.add(oid)
            if isinstance(row["trade_id"], str):
                disputed_aliases.add(row["trade_id"])
        if row.get("client_order_id") not in (None, ""):
            # Even a disputed copy can contradict a claim on another order.
            try:
                claims[identifier(row["client_order_id"])].add(oid)
            except ValueError:
                # A malformed request cannot match an eligible request ID.
                blocked.add(oid)
        previous = unique.setdefault(k, row)
        if previous is not row and not same_records([previous], [row]):
            blocked.update((oid, previous["order_id"]))
    blocked.update(unique[k]["order_id"] for k in disputed_aliases if k in unique)
    return unique, blocked


def _fill_total(record: dict, parts: list[dict]) -> Decimal:
    checked = []
    for part in parts:
        if "ticker" not in part:
            part = dict(part, ticker=part["market_ticker"])
        oid = verify_identity(part, record["ticker"], record["side"], record["action"])
        if oid != record["order_id"]:
            raise ValueError("Conflicting fill identity")
        if "client_order_id" in part and identifier(part["client_order_id"]) != record.get(
            "client_order_id"
        ):
            raise ValueError("Conflicting fill request")
        legacy = part.get("count")
        if "count" in part and type(legacy) is not int:
            raise ValueError("Invalid legacy fill quantity")
        if "count_fp" not in part and legacy is not None:
            part = dict(part, count_fp=str(legacy))
        checked.append(read_fill(part))
    return check_execution(record, checked)


def _review_one(rec: dict, order: dict, parts: list[dict] | None) -> tuple[dict, str]:
    updated, filled = apply_terminal(rec, order, pending=False)
    if parts is not None and _fill_total(updated, parts) != filled:
        raise ValueError("Incomplete or contradictory fill export")
    if updated is rec:
        return rec, ""
    if not filled:
        return updated, "voided (0 fills)"
    if "original_count" in updated:
        return updated, f"count {rec['count']} -> {updated['count']} (partial fill)"
    return updated, "terminal fill verified"


def review_orders(
    records: list[dict],
    fills: list[dict] | None,
    resting: set,
    terminal_orders: list[dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Materialize updates and fixed reasons for skipping claims. Never mutate the input."""
    candidates = eligible_orders(records, resting)
    updates, changes, skipped = {}, [], []
    grouped = defaultdict(list)
    # Include inactive rows and requests with no known order. An ID match
    # can disprove a claim, never supply a missing link.
    claims = defaultdict(set)
    for rec in records:
        request = rec.get("client_order_id")
        if isinstance(request, str) and request:
            oid = rec.get("order_id")
            claims[request].add(oid if isinstance(oid, str) else None)
    try:
        orders, blocked = _by_id(terminal_orders, "order_id", claims)
        if fills is not None:
            parts, disputed = _by_id(fills, "fill_id", claims)
            blocked.update(disputed)
            for row in parts.values():
                grouped[row["order_id"]].append(row)
        for owners in claims.values():
            if len(owners) > 1:
                blocked.update(owners)
    except (KeyError, ValueError, TypeError, ArithmeticError):
        # An unidentifiable row could belong to any candidate.
        orders, blocked = {}, set()
    for rec in candidates:
        oid = rec["order_id"]
        identity = {"ticker": rec.get("ticker"), "order_id": oid}
        try:
            order = orders[oid]
            if oid in blocked:
                raise ValueError("Conflicting evidence")
            updated, change = _review_one(rec, order, None if fills is None else grouped[oid])
        except (KeyError, TypeError, ValueError, ArithmeticError, OSError):
            skipped.append(identity)
            continue
        if change:
            updates[oid] = updated
            changes.append(dict(identity, change=change))
    revised = [
        updates.get(r["order_id"], r) if isinstance(r.get("order_id"), str) else r for r in records
    ]
    return revised, changes, skipped
