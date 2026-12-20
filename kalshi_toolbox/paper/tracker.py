"""
Paper Trading Signal Tracker

Logs hypothetical trades to SQLite and checks outcomes when markets settle.
No real money is ever risked.
"""

import math
import sqlite3
import os
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
from pathlib import Path

from .signal_review import metrics, settlement_gross, summarize


DB_PATH = os.environ.get(
    "PAPER_TRADING_DB",
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "paper_trades.db"),
)


@dataclass
class Signal:
    """A single paper-trading signal."""
    id: Optional[int]
    timestamp: str          # ISO-8601
    market_id: str
    market_title: str
    side: str               # YES / NO
    entry_price: float      # 0-1 scale (e.g. 0.85 = 85¢)
    confidence: float       # model confidence 0-1
    reasoning: str
    strategy: str           # e.g. directional, market_making
    # Outcome fields (filled after settlement)
    outcome: Optional[str]  # win / loss / push / void / pending
    settlement_price: Optional[float]
    pnl: Optional[float]    # gross per-contract P&L in dollars
    settled_at: Optional[str]


def _ensure_db(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS signals (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT NOT NULL,
            market_id       TEXT NOT NULL,
            market_title    TEXT NOT NULL,
            side            TEXT NOT NULL DEFAULT 'NO',
            entry_price     REAL NOT NULL,
            confidence      REAL,
            reasoning       TEXT,
            strategy        TEXT,
            outcome         TEXT DEFAULT 'pending',
            settlement_price REAL,
            pnl             REAL,
            settled_at      TEXT
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_signals_market
        ON signals(market_id)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_signals_outcome
        ON signals(outcome)
    """)
    conn.commit()


def get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    _ensure_db(conn)
    return conn


def log_signal(
    market_id: str,
    market_title: str,
    side: str,
    entry_price: float,
    confidence: float,
    reasoning: str,
    strategy: str = "directional",
    *, skip_pending: bool = False,
) -> Optional[int]:
    """Return the new signal id, or None when skipping an existing pending market.

    ``side`` must be yes/no in any case (stored upper-case); ``entry_price`` must be
    a finite number strictly between 0 and 1. Anything else raises ValueError.
    """
    if not isinstance(side, str) or side.strip().upper() not in ("YES", "NO"):
        raise ValueError(f"side must be 'yes' or 'no', got {side!r}")
    side = side.strip().upper()
    try:
        entry_price = float(entry_price)
    except (TypeError, ValueError):
        raise ValueError(f"entry_price must be a number, got {entry_price!r}") from None
    if not math.isfinite(entry_price) or not 0.0 < entry_price < 1.0:
        raise ValueError(f"entry_price must be finite and in (0, 1), got {entry_price!r}")
    conn = get_connection()
    try:
        if skip_pending:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute(
                "SELECT 1 FROM signals WHERE market_id = ? AND outcome = 'pending' LIMIT 1",
                (market_id,),
            ).fetchone():
                return None
        cur = conn.execute(
            """INSERT INTO signals
               (timestamp, market_id, market_title, side, entry_price, confidence, reasoning, strategy)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now(timezone.utc).isoformat(),
                market_id,
                market_title,
                side,
                entry_price,
                confidence,
                reasoning,
                strategy,
            ),
        )
        conn.commit()
        signal_id = cur.lastrowid
        return signal_id
    finally:
        conn.close()


def settle_signal(signal_id: int, settlement_price: Optional[float], *, void: bool = False) -> bool:
    """
    Settle a pending signal. ``settlement_price`` is the YES side's settlement value
    in [0, 1] (1.0 YES won, 0.0 NO won, 0.5 a half-and-half payout).

    Payout per contract is ``s`` for a YES holder and ``1 - s`` for a NO holder, and
    P&L is payout minus entry price (so 0.5 pays both sides 0.5, nobody gets a full
    win). ``void=True`` is a refund: P&L 0, outcome 'void'. A non-finite or
    out-of-range price raises ValueError and leaves the signal pending. Only
    pending signals change. Return True only when this call recorded the result.
    """
    if type(void) is not bool or (not void and type(settlement_price) is bool):
        raise ValueError("Invalid settlement terms")
    if void:
        outcome, pnl, settlement_price = "void", 0.0, None
    else:
        try:
            settlement_price = float(settlement_price)
        except (TypeError, ValueError):
            raise ValueError(f"settlement_price must be a number, got {settlement_price!r}") from None
        if not math.isfinite(settlement_price) or not 0.0 <= settlement_price <= 1.0:
            raise ValueError(f"settlement_price must be finite and in [0, 1], got {settlement_price!r}")
    conn = get_connection()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT * FROM signals WHERE id = ? AND outcome = 'pending'", (signal_id,)
        ).fetchone()
        if not row:
            return False
        if not void:
            pnl = settlement_gross(row["side"], row["entry_price"], settlement_price) / 10000
            outcome = "win" if pnl > 0 else "loss" if pnl < 0 else "push"
        changed = conn.execute(
            """UPDATE signals
               SET outcome = ?, settlement_price = ?, pnl = ?, settled_at = ?
               WHERE id = ? AND outcome = 'pending'""",
            (outcome, settlement_price, pnl, datetime.now(timezone.utc).isoformat(), signal_id),
        )
        conn.commit()
        return changed.rowcount == 1
    finally:
        conn.close()


def get_pending_signals() -> List[Dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM signals WHERE outcome = 'pending' ORDER BY timestamp").fetchall()
    result = [dict(r) for r in rows]
    conn.close()
    return result


def get_all_signals() -> List[Dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM signals ORDER BY timestamp DESC").fetchall()
    result = [dict(r) for r in rows]
    conn.close()
    return result


def review_rows() -> List[Dict]:
    """Read one consistent snapshot without initializing SQLite or reading notes."""
    path = Path(DB_PATH).absolute()
    try:
        try:
            path.stat()
        except FileNotFoundError:
            return []
        conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA trusted_schema = OFF")
            rows = conn.execute(
                "SELECT id, timestamp, side, entry_price, outcome, settlement_price, pnl, settled_at "
                "FROM signals"
            )
            return [dict(row) for row in rows]
        finally:
            conn.close()
    except (OSError, sqlite3.Error):
        raise ValueError("Results withheld. Cannot read the local signal ledger.") from None


def get_stats() -> Dict[str, Any]:
    """Keep gross fields and calculate a separate one-contract fee estimate."""
    try:
        return metrics(summarize(review_rows()))
    except (ValueError, TypeError, KeyError, OverflowError):
        raise ValueError("Results withheld. Check the local signal ledger.") from None
