"""Review terminal orders without inferring fills from a missing page or an empty book."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal

from kalshi_toolbox.agent.journal import compatible_with_account, is_pending
from kalshi_toolbox.agent.order_terms import apply_terminal
from kalshi_toolbox.utils.balances import exact_amounts, fixed_count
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


def _by_id(rows: list[dict], key: str) -> tuple[dict, set]:
    """Match exact IDs. Repeated identical records count once, differing copies conflict."""
    unique, blocked = {}, set()
    requests = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected an evidence record")
        k = identifier(row[key])
        oid = identifier(row["order_id"])
        if key == "order_id" and row.get("client_order_id") not in (None, ""):
            # Inspect even conflicting duplicates before retaining one row by
            # order ID. A second request can otherwise escape the claim check.
            request = identifier(row["client_order_id"])
            claimed = requests.setdefault(request, oid)
            if oid != claimed:
                blocked.update((claimed, oid))
        previous = unique.setdefault(k, row)
        if previous is not row and not same_records([previous], [row]):
            blocked.update((oid, previous["order_id"]))
    return unique, blocked


@exact_amounts()
def _fill_total(record: dict, parts: list[dict]) -> Decimal:
    total = Decimal(0)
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
        count = fixed_count(part.get("count_fp", str(legacy)))
        if count <= 0 or (legacy is not None and count != legacy):
            raise ValueError("Invalid fill quantity")
        total += count
    return total


def _review_one(rec: dict, order: dict, parts: list[dict] | None) -> tuple[dict, str]:
    updated, filled = apply_terminal(rec, order, pending=False)
    if parts is not None and _fill_total(rec, parts) != filled:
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
    try:
        orders, blocked = _by_id(terminal_orders, "order_id")
        if fills is not None:
            parts, disputed = _by_id(fills, "fill_id")
            blocked.update(disputed)
            for row in parts.values():
                grouped[row["order_id"]].append(row)
    except (KeyError, ValueError, TypeError, ArithmeticError):
        # An unidentifiable row could belong to any candidate.
        orders, blocked = {}, set()
    claims = _claims(records, "client_order_id")
    for rec in candidates:
        oid = rec["order_id"]
        identity = {"ticker": rec.get("ticker"), "order_id": oid}
        try:
            order = orders[oid]
            request = order.get("client_order_id")
            if oid in blocked or (claims[request] and request != rec.get("client_order_id")):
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
