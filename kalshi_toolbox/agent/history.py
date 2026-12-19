"""Read closed rows from the default launch-directory database or an explicit copy."""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from pathlib import Path

from kalshi_toolbox.utils.sqlite_snapshot import read_snapshot

ISSUES = {
    "missing": "No trading database found.",
    "empty": "No trade history yet.",
    "limit": "Use a limit from 1 to 500.",
    "invalid": "Error fetching history. Check the local database, pending writes and trade rows.",
}


class HistoryError(ValueError):
    def __init__(self, issue: str):
        super().__init__(ISSUES[issue])
        self.issue = issue


@dataclass
class Stats:
    trades: int = 0
    wins: int = 0
    pnl: Decimal = Decimal(0)

    def add(self, amount: Decimal) -> None:
        self.trades += 1
        self.wins += amount > 0
        self.pnl += amount


@dataclass
class History:
    total: Stats = field(default_factory=Stats)
    labels: dict[str, Stats] = field(default_factory=dict)
    recent: list[dict] = field(default_factory=list)
    blocked: int = 0


def _text(value: object) -> bool:
    return isinstance(value, str) and value.isprintable() and bool(value.strip())


def _pnl(row: sqlite3.Row) -> Decimal:
    # Validate *every* closed row. SQLite SUM can silently skip NULL or coerce text.
    for key in ("entry_price", "exit_price", "quantity", "pnl"):
        if type(row[key]) not in (int, float) or not math.isfinite(row[key]):
            raise ValueError("Invalid number")
    if (
        not _text(row["market_id"])
        or not _text(row["side"])
        or row["side"].lower() not in ("yes", "no")
        or not _text(row["entry_timestamp"])
        or row["instant"] is None
        or (row["strategy"] not in (None, "") and not _text(row["strategy"]))
        or not (0 <= row["entry_price"] <= 1 and 0 <= row["exit_price"] <= 1)
        or row["quantity"] <= 0
    ):
        raise ValueError("Invalid trade row")
    return Decimal(str(row["pnl"]))


def _collect(db: sqlite3.Connection, limit: int) -> History:
    report = History()
    names = {
        row["name"]: row["type"]
        for row in db.execute(
            "SELECT name, type FROM sqlite_master WHERE name IN ('trade_logs', 'blocked_trades')"
        )
    }
    if any(kind != "table" for kind in names.values()):
        raise ValueError("Expected a trade table")
    if "trade_logs" not in names or not db.execute("SELECT 1 FROM trade_logs LIMIT 1").fetchone():
        return report
    # Order by actual entry instant, including UTC offsets. Keep only the
    # requested recent rows in the output while checking the entire ledger.
    rows = db.execute(
        """
        SELECT market_id, side, entry_price, exit_price, quantity, pnl,
               entry_timestamp, strategy, julianday(entry_timestamp) AS instant
        FROM trade_logs ORDER BY instant DESC, rowid DESC
        """
    )
    for row in rows:
        value = _pnl(row)
        report.total.add(value)
        label = row["strategy"] or "unknown"
        report.labels.setdefault(label, Stats()).add(value)
        if len(report.recent) < limit:
            trade = dict(row)
            del trade["instant"]
            report.recent.append(trade)
    if "blocked_trades" in names:
        report.blocked = db.execute("SELECT COUNT(*) FROM blocked_trades").fetchone()[0]
    if not math.isfinite(float(report.total.pnl)):
        raise ValueError("Invalid aggregate")
    return report


def history(limit: int, database: str | None = None) -> History:
    """The default matches DatabaseManager(). Never fall back to an installation or runtime."""
    if type(limit) is not int or not 1 <= limit <= 500:
        raise HistoryError("limit")
    try:
        path = Path("trading_system.db" if database is None else database)
        with localcontext() as context:
            context.prec = 48
            report = read_snapshot(path, lambda db: _collect(db, limit))
    except (OSError, sqlite3.Error, ValueError, TypeError, ArithmeticError):
        raise HistoryError("invalid") from None
    if report is None:
        raise HistoryError("missing")
    if not report.total.trades:
        raise HistoryError("empty")
    return report
