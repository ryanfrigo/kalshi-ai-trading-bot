"""Proof of gross sell proceeds from individual fills, in exact decimal USD."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal

from kalshi_toolbox.utils.balances import exact_amounts, fixed_amount, fixed_count
from kalshi_toolbox.utils.direct_receipts import reported_count
from kalshi_toolbox.utils.execution_time import execution_time
from kalshi_toolbox.utils.exit_receipts import ExitReceipt, storage_text, stored_total
from kalshi_toolbox.utils.order_evidence import identifier, side_limit, verify_identity
from kalshi_toolbox.utils.order_values import book_price


@dataclass(frozen=True)
class SaleFill:
    fill_id: str
    order_id: str
    trade_id: str
    created: str
    quantity: Decimal
    price: Decimal
    fee: Decimal
    is_taker: bool

    @exact_amounts()
    def record(self, request_id: str) -> tuple:
        return (
            self.fill_id,
            request_id,
            self.order_id,
            self.trade_id,
            self.created,
            format(self.quantity.normalize(), "f"),
            format(self.price.normalize(), "f"),
            format(self.fee.normalize(), "f"),
            int(self.is_taker),
        )


@exact_amounts()
def sale_fill(row: dict, saved: dict, order_id: str, now: datetime) -> SaleFill:
    """Check the original sold leg, including price and quantity aliases."""
    side = saved["side"].lower()
    if verify_identity(row, saved["market_id"], side, "sell") != order_id:
        raise ValueError("different order")
    coid = saved["client_order_id"]
    if row.get("client_order_id", coid) != coid:
        raise ValueError("different request")
    quantity = fixed_count(row["count_fp"])
    price = side_limit(row, side)
    if (
        not quantity
        or reported_count(row, "count") != quantity
        or price * 100 < saved["limit_cents"]
        or type(row["is_taker"]) is not bool
    ):
        raise ValueError("inconsistent sale terms")
    for leg, value in (
        ("yes", price if side == "yes" else 1 - price),
        ("no", price if side == "no" else 1 - price),
    ):
        field = leg + "_price"
        if field in row and (type(row[field]) is not int or row[field] != value * 100):
            raise ValueError("price alias conflicts")
    at = datetime.fromisoformat(row["created_time"])
    if at.utcoffset() is None:
        raise ValueError("unverified fill timestamp")
    at = at.astimezone(timezone.utc)
    start = datetime.strptime(saved["created_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    if not start <= at <= now:
        raise ValueError("fill outside request window")
    if "ts" in row and (type(row["ts"]) is not int or row["ts"] != int(at.timestamp())):
        raise ValueError("conflicting fill timestamps")
    return SaleFill(
        identifier(row["fill_id"]),
        order_id,
        identifier(row["trade_id"]),
        at.isoformat(timespec="microseconds"),
        quantity,
        price,
        fixed_amount(row["fee_cost"]),
        row["is_taker"],
    )


def _fill_groups(saved: dict, fills: tuple[SaleFill, ...]) -> list[list[SaleFill]]:
    """Check each component before offsetting errors could disappear in a total."""
    # The writer awaits SQLite between checking and recording these exact objects.
    if type(fills) is not tuple:
        raise ValueError("immutable sale evidence required")
    start = datetime.strptime(saved["created_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    groups: dict[datetime, list[SaleFill]] = {}
    for part in fills:
        if type(part) is not SaleFill or type(part.is_taker) is not bool:
            raise ValueError("invalid sale fill")
        identifier(part.fill_id)
        identifier(part.trade_id)
        stamp = execution_time(part.created)
        count = fixed_count(storage_text(part.quantity))
        price = book_price(storage_text(part.price))
        fixed_amount(storage_text(part.fee))
        if not start <= stamp <= now or not count or not saved["limit_cents"] <= price * 100 < 100:
            raise ValueError("fill outside sale terms")
        groups.setdefault(stamp, []).append(part)
    return [groups[stamp] for stamp in sorted(groups)]


@exact_amounts()
def check_fills(saved: dict, fills: tuple[SaleFill, ...], receipt: ExitReceipt) -> None:
    """Match cumulative execution totals and the whole previously credited prefix.

    A match on total alone cannot establish whether the first partial fill
    belonged to this order. Do not split a same-time group to force a match.
    """
    prior = fixed_count(saved["filled"])
    amount = stored_total(saved["proceeds"])
    fees = None if saved["fees"] is None else stored_total(saved["fees"])
    seen = set()
    total = gross = charged = Decimal(0)
    matched = not prior and not amount and fees is None
    for group in _fill_groups(saved, fills):
        for fill in group:
            if fill.order_id != receipt.order_id or fill.fill_id in seen:
                raise ValueError("conflicting trade identity")
            seen.add(fill.fill_id)
            total += fill.quantity
            gross += fill.quantity * fill.price
            charged += fill.fee
        if total == prior:
            matched = gross == amount and (fees is None or fees == charged)
    if (
        not matched
        or total != receipt.filled
        or gross != receipt.proceeds
        or receipt.fees != (charged if total else None)
    ):
        raise ValueError("fill history cannot support the sale")


@exact_amounts()
def checked_sale(order: dict, saved: dict, fills: tuple[SaleFill, ...], ioc: bool) -> ExitReceipt:
    """Never derive a sale from a limit, purchase cost, or estimated fee."""
    quantity = fixed_count(order["fill_count_fp"])
    remaining = fixed_count(order["remaining_count_fp"])
    gross = sum((f.quantity * f.price for f in fills), Decimal(0))
    fees = sum((f.fee for f in fills), Decimal(0))
    if "average_fill_price" in order and order["average_fill_price"] is not None:
        yes = fixed_amount(order["average_fill_price"])
        actual = yes if saved["side"] == "YES" else 1 - yes
        if not quantity or actual * quantity != gross:
            raise ValueError("conflicting execution average")
    if "average_fee_paid" in order and order["average_fee_paid"] is not None:
        if not quantity or fixed_amount(order["average_fee_paid"]) * quantity != fees:
            raise ValueError("conflicting fee average")
    for role in ("taker", "maker"):
        key = role + "_fees_dollars"
        expected = sum((f.fee for f in fills if f.is_taker == (role == "taker")), Decimal(0))
        if key in order and fixed_amount(order[key]) != expected:
            raise ValueError("conflicting role fees")
    receipt = ExitReceipt(
        "resting" if order["status"] == "resting" else "terminal",
        identifier(order["order_id"]),
        quantity,
        remaining,
        gross,
        fees if quantity else None,
        ioc,
    )
    check_fills(saved, fills, receipt)
    return receipt


FILL_ROWS = """
    SELECT fill_id, client_order_id, order_id, trade_id, created, quantity, price, fee, is_taker
    FROM exit_fills WHERE client_order_id = ?
"""


def _fill_evidence(request_id: str, records) -> str:
    """Stable across pagination and insertion order. Detect drift, not malicious edits."""
    rows = sorted(tuple(record) for record in records)
    payload = json.dumps([request_id, rows], separators=(",", ":"), allow_nan=False)
    return f"v1:{len(rows)}:{hashlib.sha256(payload.encode('ascii')).hexdigest()}"


def verify_saved_fills(request_id: str, evidence: str, records) -> None:
    """A missing set of detailed fills must never look like a direct acknowledgement."""
    if evidence == "legacy":
        # Older databases had no way to distinguish a direct response from a lost set.
        return
    if evidence == "aggregate" and not records:
        return
    if evidence != _fill_evidence(request_id, records):
        raise ValueError("previously saved fills changed or disappeared")


async def persist_fills(
    db, request_id: str, fills: tuple[SaleFill, ...] | None, previous: str
) -> str:
    """Compare the stored set before accepting additional exchange evidence."""
    cursor = await db.execute(FILL_ROWS, (request_id,))
    saved = await cursor.fetchall()
    verify_saved_fills(request_id, previous, saved)
    if fills is None:
        if saved:
            raise ValueError("direct receipt would discard fill evidence")
        return "aggregate"
    expected = {part.fill_id: part.record(request_id) for part in fills}
    evidence = _fill_evidence(request_id, expected.values())
    for row in saved:
        if expected.pop(row[0], None) != tuple(row):
            raise ValueError("previous fill changed or disappeared")
    if expected:
        await db.executemany(
            """
            INSERT INTO exit_fills (fill_id, client_order_id, order_id, trade_id, created,
                                    quantity, price, fee, is_taker)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            list(expected.values()),
        )
    return evidence
