"""Read entry and exit receipts from one inactive SQLite snapshot. No client or settings."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from itertools import groupby
from pathlib import Path
from typing import Callable

from kalshi_toolbox.agent.order_links import OrderReferences
from kalshi_toolbox.utils.balances import exact_amounts, fixed_amount, fixed_count
from kalshi_toolbox.utils.exit_fills import FILL_ROWS, SaleFill, check_fills, verify_saved_fills
from kalshi_toolbox.utils.exit_receipts import (
    ExitReceipt,
    PENDING_EXIT_PREFIX,
    UNRESOLVED_EXIT_POSITION,
    contracts,
    stored_total,
)
from kalshi_toolbox.utils.order_evidence import identifier
from kalshi_toolbox.utils.sqlite_snapshot import read_snapshot

DEFAULT_DATABASE = Path("trading_system.db")

REVIEW = {
    "database": "Check the database copy, schema, links and unfinished writes.",
    "entries": "Review the local database and entry requests, prices and fees.",
    "exits": "Review pending sales, order identity, gross proceeds and fees. Keep holds in place.",
}
# Only these fixed labels and instructions may reach CLI output. Never
# interpolate exception text, local paths, exchange identifiers or amounts.
REASONS = {
    "copy_unavailable": "Use a stable, inactive copy. Preserve sidecars and check permissions.",
    "schema_incomplete": "Check the backup and software version. Keep the original unchanged.",
    "entry_identity": "Verify a unique position and request ID for each purchase.",
    "entry_pending": "A purchase may have been sent. Do not resend it. Check order history and fills.",
    "entry_review": "The purchase outcome is unverified. Reconcile the original request privately.",
    "entry_fee": "Verify the purchase fee from an original receipt. Never assume a missing fee is zero.",
    "entry_record": "Check the purchase record, order ID, fill size, limit, price and fee fields.",
    "entry_position": "Compare the purchase with its linked position, side, entry basis and size.",
    "exit_identity": "Check for repeated order or request IDs across purchases and sales.",
    "exit_pending": "A sale may have been sent. Keep the hold and reconcile the original order.",
    "exit_resting": "Verify the resting order, partial fills and remaining inventory independently.",
    "exit_reference": "Trace the position's stored exit request and any earlier order IDs.",
    "exit_fee": "Verify the sale fee from an original receipt. Never assume a missing fee is zero.",
    "exit_fills": "Compare individual sale fills, fees and their saved totals against original evidence.",
    "exit_inventory": "Follow each sale from the prior remaining size. Check the linked position and basis.",
    "exit_record": "Check the sale record, order ID, limit, proceeds, count and fee fields.",
}
_INVALID = (KeyError, IndexError, OSError, TypeError, ValueError, ArithmeticError, sqlite3.Error)


@exact_amounts()
def _entry_complete(row: sqlite3.Row) -> bool:
    identifier(row["client_order_id"])
    identifier(row["market_id"])
    requested, limit = row["requested_count"], row["limit_cents"]
    if (
        row["side"] not in ("YES", "NO")
        or type(requested) is not int
        or requested <= 0
        or type(limit) is not int
        or not 1 <= limit <= 99
    ):
        return False
    state = row["state"]
    count, price, fee = row["fill_count"], row["average_price"], row["average_fee"]
    if state == "rejected":
        return all(value is None for value in (row["order_id"], count, price, fee))
    if identifier(row["order_id"]).startswith(PENDING_EXIT_PREFIX):
        return False
    if state == "unfilled":
        return fixed_count(count) == 0 and price is None and fee is None
    if state not in ("filled", "partial"):
        return False
    filled = fixed_count(count)
    fixed_amount(fee)
    return (
        0 < filled <= requested
        and (filled == requested) == (state == "filled")
        and 0 < fixed_amount(price) * 100 <= limit
    )


def _unique_requests(db: sqlite3.Connection, *, sales: bool) -> bool:
    # A restored copy may have lost the original uniqueness constraints.
    table = "exit_receipts" if sales else "entry_receipts"
    return bool(
        db.execute(
            f"""
        SELECT COUNT(*) = COUNT(DISTINCT client_order_id)
               AND COUNT(order_id) = COUNT(DISTINCT order_id)
        FROM {table}
    """
        ).fetchone()[0]
    )


def _entry_position_matches(row: sqlite3.Row) -> bool:
    # Closed positions can be replaced. Never join by market or timestamp.
    if row["held_id"] is None:
        return True
    if (
        row["market_id"] != row["held_market"]
        or row["side"] != row["held_side"]
        or type(row["live"]) is not int
    ):
        return False
    quantity = contracts(row["quantity"])
    if row["state"] in ("rejected", "unfilled"):
        return (
            row["live"] == 0
            and row["status"] in ("open", "voided")
            and quantity == row["requested_count"]
        )
    filled = fixed_count(row["fill_count"])
    return (
        row["live"] == 1
        and row["status"] in ("open", "closed")
        and type(row["entry_price"]) in (float, int)
        and Decimal(str(row["entry_price"])) == fixed_amount(row["average_price"])
        and 0 < quantity <= filled
        and (row["status"] != "open" or row["exit_id"] is not None or quantity == filled)
    )


def _entries(db: sqlite3.Connection) -> str | None:
    if not _unique_requests(db, sales=False):
        return "entry_identity"
    rows = db.execute(
        """
        SELECT e.position_id, e.client_order_id, e.market_id, e.side, e.requested_count,
               e.limit_cents, e.state, e.order_id, e.fill_count, e.average_price, e.average_fee,
               p.id AS held_id, p.market_id AS held_market, p.side AS held_side,
               p.live, p.status, p.entry_price, p.quantity, x.position_id AS exit_id
        FROM entry_receipts AS e LEFT JOIN positions AS p ON e.position_id = p.id
        LEFT JOIN (SELECT DISTINCT position_id FROM exit_receipts) AS x
            ON e.position_id = x.position_id
        ORDER BY e.position_id
    """
    )
    previous = 0
    for row in rows:
        position = row["position_id"]
        if type(position) is not int or position <= previous:
            return "entry_identity"
        if row["state"] == "pending":
            return "entry_pending"
        if row["state"] == "review":
            return "entry_review"
        if row["state"] in ("partial", "filled") and row["average_fee"] is None:
            return "entry_fee"
        if not _entry_complete(row):
            return "entry_record"
        if not _entry_position_matches(row):
            return "entry_position"
        previous = position
    return None


def _fill(row: sqlite3.Row, start: datetime, limit: int) -> SaleFill:
    timestamp = datetime.fromisoformat(row["created"])
    price = fixed_amount(row["price"])
    count = fixed_count(row["quantity"])
    if (
        not start <= timestamp <= datetime.now(timezone.utc)
        or row["is_taker"] not in (0, 1)
        or count <= 0
        or not limit <= price * 100 < 100
    ):
        raise ValueError("Invalid local sale fill")
    return SaleFill(
        identifier(row["fill_id"]),
        identifier(row["order_id"]),
        identifier(row["trade_id"]),
        row["created"],
        count,
        price,
        fixed_amount(row["fee"]),
        bool(row["is_taker"]),
    )


@exact_amounts()
def _exit_issue(db: sqlite3.Connection, row: dict) -> str | None:
    if row["state"] not in ("terminal", "rejected"):
        return "exit_record"
    request = identifier(row["client_order_id"])
    identifier(row["market_id"])
    datetime.fromisoformat(row["entry_time"])
    start = datetime.strptime(row["created_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    limit = row["limit_cents"]
    requested = fixed_count(row["requested_count"])
    filled = fixed_count(row["filled"])
    proceeds = stored_total(row["proceeds"])
    if (
        row["side"] not in ("YES", "NO")
        or type(row["position_id"]) is not int
        or row["position_id"] <= 0
        or not 0 < row["entry_price"] < 1
        or type(limit) is not int
        or not 1 <= limit <= 99
        or not 0 < requested <= fixed_count(row["starting_quantity"])
        or filled > requested
        or fixed_count(row["remaining"])
    ):
        return "exit_record"
    parts = db.execute(FILL_ROWS, (request,)).fetchall()
    try:
        verify_saved_fills(request, row["fill_evidence"], parts)
        fills = tuple(_fill(part, start, limit) for part in parts)
    except _INVALID:
        return "exit_fills"
    if row["state"] == "rejected":
        clean = (
            row["order_id"] is None
            and row["ioc"] in (None, 1)
            and not fills
            and not filled
            and not proceeds
            and row["fees"] is None
        )
        return None if clean else "exit_record"
    oid = identifier(row["order_id"])
    if oid.startswith(PENDING_EXIT_PREFIX) or row["ioc"] not in (0, 1):
        return "exit_record"
    if not filled:
        clean = not fills and not proceeds and row["fees"] is None
        return None if clean else "exit_record"
    if row["fees"] is None:
        return "exit_fee"
    fees = stored_total(row["fees"])
    if not filled * limit <= proceeds * 100 < filled * 100:
        return "exit_record"
    if fills:
        receipt = ExitReceipt(
            "terminal", oid, filled, fixed_count(row["remaining"]), proceeds, fees, bool(row["ioc"])
        )
        try:
            check_fills(row, fills, receipt)
        except _INVALID:
            return "exit_fills"
    return None


@exact_amounts()
def _sale_sequence(db: sqlite3.Connection, position_id: int, rows) -> str | None:
    """Reconcile one position ID even after the position cache is replaced."""
    terms = None
    changes = []
    for row in rows:
        reason = _exit_issue(db, dict(row))
        if reason is not None:
            return reason
        current = (
            row["market_id"],
            row["side"],
            Decimal(str(row["entry_price"])),
            datetime.fromisoformat(row["entry_time"]),
        )
        if terms is not None and terms != current:
            return "exit_inventory"
        terms = current
        # The database clock has second precision. Within a tie, inventory
        # only decreases. Verify nonfills before any sale of the same size.
        changes.append(
            (
                datetime.strptime(row["created_at"], "%Y-%m-%d %H:%M:%S"),
                -fixed_count(row["starting_quantity"]),
                fixed_count(row["filled"]),
            )
        )

    entry = db.execute(
        """SELECT state, market_id, side, average_price, fill_count
           FROM entry_receipts WHERE position_id=?""",
        (position_id,),
    ).fetchone()
    remaining = None
    if entry is not None:
        if (
            entry["state"] not in ("filled", "partial")
            or (entry["market_id"], entry["side"], fixed_amount(entry["average_price"]))
            != terms[:3]
        ):
            return "exit_inventory"
        remaining = fixed_count(entry["fill_count"])

    for _, negative_start, sold in sorted(changes):
        start = -negative_start
        if remaining is not None and remaining != start:
            return "exit_inventory"
        remaining = start - sold

    held = db.execute(
        """SELECT market_id, side, entry_price, timestamp, live, status, quantity
           FROM positions WHERE id=?""",
        (position_id,),
    ).fetchone()
    if held is None:
        return None
    if (
        held["live"] != 1
        or held["status"] not in ("open", "closed")
        or (
            held["market_id"],
            held["side"],
            Decimal(str(held["entry_price"])),
            datetime.fromisoformat(held["timestamp"]),
        )
        != terms
    ):
        return "exit_inventory"
    # A close can include a separate settlement. Closed rows retain historical
    # quantity in this schema, so only open rows can prove a remaining size.
    if held["status"] == "open" and (remaining <= 0 or contracts(held["quantity"]) != remaining):
        return "exit_inventory"
    return None


def _exits(db: sqlite3.Connection) -> str | None:
    if not _unique_requests(db, sales=True):
        return "exit_identity"
    if db.execute("SELECT 1 FROM exit_receipts WHERE state='pending' LIMIT 1").fetchone():
        return "exit_pending"
    if db.execute("SELECT 1 FROM exit_receipts WHERE state='resting' LIMIT 1").fetchone():
        return "exit_resting"
    if db.execute(
        """
        SELECT COUNT(*) != COUNT(DISTINCT fill_id) FROM exit_fills
    """
    ).fetchone()[0]:
        return "exit_fills"
    if db.execute(UNRESOLVED_EXIT_POSITION + " LIMIT 1").fetchone():
        return "exit_reference"
    if db.execute(
        """
        SELECT f.fill_id, f.order_id, f.trade_id, f.created, f.quantity, f.price, f.fee, f.is_taker
        FROM exit_fills AS f
        LEFT JOIN exit_receipts AS r ON f.client_order_id = r.client_order_id
        WHERE r.client_order_id IS NULL LIMIT 1
    """
    ).fetchone():
        return "exit_fills"
    if db.execute(
        """
        SELECT 1 FROM exit_receipts AS r JOIN entry_receipts AS e
        ON e.client_order_id = r.client_order_id OR e.order_id = r.order_id LIMIT 1
    """
    ).fetchone():
        return "exit_identity"
    columns = {col[1] for col in db.execute("PRAGMA table_info(exit_receipts)")}
    evidence = "fill_evidence" if "fill_evidence" in columns else "'legacy' AS fill_evidence"
    rows = db.execute(
        f"""
        SELECT client_order_id, position_id, market_id, side, entry_time, entry_price,
               starting_quantity, requested_count, limit_cents, state, order_id,
               ioc, filled, remaining, proceeds, fees, created_at, {evidence} FROM exit_receipts
        ORDER BY position_id
    """
    )
    for position_id, group in groupby(rows, key=lambda row: row["position_id"]):
        issue = _sale_sequence(db, position_id, group)
        if issue is not None:
            return issue
    return None


def _review(db: sqlite3.Connection) -> dict[str, str]:
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
    if not {"positions", "entry_receipts", "exit_receipts", "exit_fills"} <= tables:
        return {"database": "schema_incomplete"}
    findings = {}
    for section, check, fallback in (
        ("entries", _entries, "entry_record"),
        ("exits", _exits, "exit_record"),
    ):
        try:
            reason = check(db)
        except _INVALID:
            reason = fallback
        if reason is not None:
            findings[section] = reason
    return findings


def _read_findings(
    path: Path | None, review: Callable[[sqlite3.Connection], dict[str, str]]
) -> dict[str, str]:
    implicit = path is None
    try:
        data = read_snapshot(DEFAULT_DATABASE if implicit else path, review)
    except _INVALID:
        # Preserve the existing account-review code for unreadable default files.
        return {"entries" if implicit else "database": "copy_unavailable"}
    if data is None:
        return {} if implicit else {"database": "copy_unavailable"}
    return data


def receipt_findings(path: Path | None) -> dict[str, str]:
    """First failed check per section, in one snapshot. None is the account default."""
    return _read_findings(path, _review)


def check_database(
    path: Path | None = None, *,
    resting: OrderReferences = OrderReferences(),
    recorded: OrderReferences = OrderReferences(),
) -> list[str]:
    """Check trusted receipt sections against other records inside the same snapshot."""
    def account_review(db: sqlite3.Connection) -> dict[str, str]:
        findings = _review(db)
        if "database" in findings or not (resting or recorded):
            return findings
        for section, table in (("entries", "entry_receipts"), ("exits", "exit_receipts")):
            if section in findings:
                continue
            for order, request in db.execute(f"SELECT order_id, client_order_id FROM {table}"):
                if resting.includes(order, request):
                    findings["resting_match"] = section
                if recorded.includes(order, request):
                    findings["receipt_overlap"] = section
        return findings

    return list(_read_findings(path, account_review))
