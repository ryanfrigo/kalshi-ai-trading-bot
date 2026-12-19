"""Read entry and exit receipts from one inactive SQLite snapshot. No client or settings."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from kalshi_toolbox.utils.balances import exact_amounts, fixed_amount, fixed_count
from kalshi_toolbox.utils.exit_fills import FILL_ROWS, SaleFill, check_fills, verify_saved_fills
from kalshi_toolbox.utils.exit_receipts import ExitReceipt, PENDING_EXIT_PREFIX, stored_total
from kalshi_toolbox.utils.order_evidence import identifier
from kalshi_toolbox.utils.sqlite_snapshot import read_snapshot

REVIEW = {
    "database": "Check the database copy, schema, links and unfinished writes.",
    "entries": "Review the local database and entry requests, prices and fees.",
    "exits": "Review pending sales, order identity, gross proceeds and fees. Keep holds in place.",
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


def _entries(db: sqlite3.Connection) -> bool:
    if not _unique_requests(db, sales=False):
        return False
    rows = db.execute(
        """
        SELECT client_order_id, market_id, side, requested_count, limit_cents,
               state, order_id, fill_count, average_price, average_fee
        FROM entry_receipts
    """
    )
    return all(_entry_complete(row) for row in rows)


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
def _exit_complete(db: sqlite3.Connection, row: dict) -> bool:
    if row["state"] not in ("terminal", "rejected"):
        return False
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
        return False
    parts = db.execute(FILL_ROWS, (request,)).fetchall()
    verify_saved_fills(request, row["fill_evidence"], parts)
    fills = tuple(_fill(part, start, limit) for part in parts)
    if row["state"] == "rejected":
        return (
            row["order_id"] is None
            and row["ioc"] in (None, 1)
            and not fills
            and not filled
            and not proceeds
            and row["fees"] is None
        )
    oid = identifier(row["order_id"])
    if oid.startswith(PENDING_EXIT_PREFIX) or row["ioc"] not in (0, 1):
        return False
    if not filled:
        return not fills and not proceeds and row["fees"] is None
    fees = stored_total(row["fees"])
    if not filled * limit <= proceeds * 100 < filled * 100:
        return False
    if fills:
        receipt = ExitReceipt(
            "terminal", oid, filled, fixed_count(row["remaining"]), proceeds, fees, bool(row["ioc"])
        )
        check_fills(row, fills, receipt)
    return True


def _exits(db: sqlite3.Connection) -> bool:
    if not _unique_requests(db, sales=True):
        return False
    if db.execute(
        """
        SELECT COUNT(*) != COUNT(DISTINCT fill_id) FROM exit_fills
    """
    ).fetchone()[0]:
        return False
    # The position cache can be replaced. Check references it still carries
    # without requiring superseded positions to exist forever.
    if db.execute(
        """
        SELECT 1 FROM positions AS p
        LEFT JOIN exit_receipts AS r ON p.exit_request_id = r.client_order_id
        WHERE p.exit_order_id IS NOT NULL OR p.exit_order_filled IS NOT NULL
           OR COALESCE(p.exit_order_read_failures, 0) != 0
           OR (p.exit_request_id IS NOT NULL AND (
                  r.position_id IS NOT p.id OR r.market_id IS NOT p.market_id
                  OR r.side IS NOT p.side OR r.entry_price IS NOT p.entry_price))
        LIMIT 1
    """
    ).fetchone():
        return False
    if db.execute(
        """
        SELECT f.fill_id, f.order_id, f.trade_id, f.created, f.quantity, f.price, f.fee, f.is_taker
        FROM exit_fills AS f
        LEFT JOIN exit_receipts AS r ON f.client_order_id = r.client_order_id
        WHERE r.client_order_id IS NULL LIMIT 1
    """
    ).fetchone():
        return False
    if db.execute(
        """
        SELECT 1 FROM exit_receipts AS r JOIN entry_receipts AS e
        ON e.client_order_id = r.client_order_id OR e.order_id = r.order_id LIMIT 1
    """
    ).fetchone():
        return False
    columns = {col[1] for col in db.execute("PRAGMA table_info(exit_receipts)")}
    evidence = "fill_evidence" if "fill_evidence" in columns else "'legacy' AS fill_evidence"
    rows = db.execute(
        f"""
        SELECT client_order_id, position_id, market_id, side, entry_time, entry_price,
               starting_quantity, requested_count, limit_cents, state, order_id,
               ioc, filled, remaining, proceeds, fees, created_at, {evidence} FROM exit_receipts
    """
    )
    return all(_exit_complete(db, dict(row)) for row in rows)


def _review(db: sqlite3.Connection) -> list[str]:
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
    if not {"positions", "entry_receipts", "exit_receipts", "exit_fills"} <= tables:
        return ["database"]
    issues = []
    for code, check in (("entries", _entries), ("exits", _exits)):
        try:
            if not check(db):
                issues.append(code)
        except _INVALID:
            issues.append(code)
    return issues


def check_database(path: Path | None = None) -> list[str]:
    """The default database is optional for a journal-only account check."""
    implicit = path is None
    try:
        data = read_snapshot(Path("trading_system.db") if implicit else path, _review)
    except _INVALID:
        # Preserve the existing account-review code for unreadable default files.
        return ["entries"] if implicit else ["database"]
    if data is None:
        return [] if implicit else ["database"]
    return data
