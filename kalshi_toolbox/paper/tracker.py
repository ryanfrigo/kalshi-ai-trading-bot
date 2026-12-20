"""
Paper Trading Signal Tracker

Logs hypothetical trades to SQLite and checks outcomes when markets settle.
No real money is ever risked.
"""

from contextlib import closing
import math
import sqlite3
import os
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Dict, List, Optional
from dataclasses import dataclass

from kalshi_toolbox.utils.fees import taker_fee


def default_path() -> str:
    """Respect existing ledgers without requiring writes to a fresh installation."""
    if "PAPER_TRADING_DB" in os.environ:
        return os.path.expanduser(os.environ["PAPER_TRADING_DB"])
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    legacy = os.path.join(root, "data", "paper_trades.db")
    if os.path.lexists(legacy) or os.path.isfile(os.path.join(root, "pyproject.toml")):
        return legacy
    return os.path.expanduser("~/.local/share/kalshi-toolbox/paper_trades.db")


DB_PATH = default_path()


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
    pnl: Optional[float]    # per-contract P&L in dollars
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


def _paper_file(path: str) -> None:
    """Create owner-only stores. Never follow aliases into another ledger."""
    if not path or path == ":memory:" or path.startswith("file:"):
        raise ValueError("Choose a paper database file")
    os.makedirs(os.path.dirname(os.path.abspath(path)), mode=0o700, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        if os.path.islink(path) or not os.path.isfile(path) or os.stat(path).st_nlink != 1:
            raise ValueError("Expected a regular paper database with a single link")
    else:
        os.close(fd)


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    )}


def analysis_path() -> str:
    """Keep analysis history separate from positions and from the signal ledger."""
    path = os.fspath(DB_PATH) + ".analysis.db"
    _paper_file(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        app_id = conn.execute("PRAGMA application_id").fetchone()[0]
        if not app_id and not _tables(conn):
            conn.execute("PRAGMA application_id = 0x4b504131")  # KPA1
        elif app_id != 0x4B504131:
            raise ValueError("The analysis path already contains another database")
    return path


def get_connection() -> sqlite3.Connection:
    path = os.fspath(DB_PATH)
    _paper_file(path)
    conn = sqlite3.connect(path)
    try:
        conn.row_factory = sqlite3.Row
        tables = _tables(conn)
        if tables - {"signals"} or conn.execute("PRAGMA application_id").fetchone()[0]:
            raise ValueError("The paper path already contains another database")
        if "signals" in tables:
            columns = {r[1] for r in conn.execute("PRAGMA table_info(signals)")}
            if columns != set(Signal.__annotations__):
                raise ValueError("Unexpected signal table. Check the paper database path.")
        _ensure_db(conn)
        return conn
    except BaseException:
        conn.close()
        raise


def has_signal(market_id: str) -> bool:
    with closing(get_connection()) as conn:
        return conn.execute("SELECT 1 FROM signals WHERE market_id = ? LIMIT 1", (market_id,)).fetchone() is not None


def log_signal(
    market_id: str,
    market_title: str,
    side: str,
    entry_price: float,
    confidence: float,
    reasoning: str,
    strategy: str = "directional",
    *,
    once_per_market: bool = False,
    current: Callable[[], bool] | None = None,
) -> Optional[int]:
    """Return the signal id, or None for a duplicate in once-per-market mode.

    ``side`` must be yes/no in any case (stored upper-case); ``entry_price`` must be
    a finite number strictly between 0 and 1. Anything else raises ValueError.

    For scans, recheck the observation without I/O to the exchange before
    opening the store and on both sides of the insert under the writer lock.
    """
    def require_current():
        if current is not None and current() is not True:
            raise ValueError("The paper observation or ledger is no longer current")

    if not isinstance(side, str) or side.strip().upper() not in ("YES", "NO"):
        raise ValueError(f"side must be 'yes' or 'no', got {side!r}")
    side = side.strip().upper()
    try:
        entry_price = float(entry_price)
    except (TypeError, ValueError):
        raise ValueError(f"entry_price must be a number, got {entry_price!r}") from None
    if not math.isfinite(entry_price) or not 0.0 < entry_price < 1.0:
        raise ValueError(f"entry_price must be finite and in (0, 1), got {entry_price!r}")
    require_current()
    with closing(get_connection()) as conn, conn:
        # Wait for the writer lock before stamping the simulated entry.
        conn.execute("BEGIN IMMEDIATE")
        require_current()
        cur = conn.execute(
            """INSERT INTO signals
               (timestamp, market_id, market_title, side, entry_price, confidence, reasoning, strategy)
               SELECT ?, ?, ?, ?, ?, ?, ?, ?
               WHERE NOT ? OR NOT EXISTS (SELECT 1 FROM signals WHERE market_id = ?)""",
            (
                datetime.now(timezone.utc).isoformat(),
                market_id,
                market_title,
                side,
                entry_price,
                confidence,
                reasoning,
                strategy,
                once_per_market,
                market_id,
            ),
        )
        require_current()  # A failing check rolls the pending insert back.
        return cur.lastrowid if cur.rowcount else None


def ledger_identity() -> tuple[str, int, int]:
    """Detect a path switch or replacement without rejecting unrelated inserts."""
    path = os.path.abspath(DB_PATH)
    info = os.stat(path, follow_symlinks=False)
    return path, info.st_dev, info.st_ino


def pending_batch() -> tuple[tuple[str, int, int], list[dict]]:
    """Capture the ledger and pending rows before any public market reads."""
    _paper_file(os.fspath(DB_PATH))
    key = ledger_identity()
    pending = get_pending_signals()
    if key != ledger_identity():
        raise ValueError("The paper ledger changed during the read")
    return key, pending


def check_pending(row: dict | sqlite3.Row) -> None:
    """A pending row must be a complete entry with no prior outcome fields."""
    price = row["entry_price"]
    if (row["outcome"] != "pending" or row["side"] not in ("YES", "NO")
            or type(price) not in (int, float) or not 0 < price < 1
            or any(row[name] is not None for name in ("settlement_price", "pnl", "settled_at"))):
        raise ValueError("Conflicting pending paper record")


def settle_signal(signal_id: int, settlement_price: float | Decimal | None, *,
                  void: bool = False, settled_at: Optional[datetime] = None,
                  expected: tuple[tuple[str, int, int], dict] | None = None) -> bool:
    """
    Settle a pending signal. ``settlement_price`` is the YES side's settlement value
    in [0, 1] (1.0 YES won, 0.0 NO won, 0.5 a half-and-half payout).

    Payout per contract is ``s`` for a YES holder and ``1 - s`` for a NO holder, and
    P&L is payout minus entry price (so 0.5 pays both sides 0.5, nobody gets a full
    win). ``void=True`` is a refund: P&L 0, outcome 'void'. A non-finite or
    out-of-range price raises ValueError and leaves the signal pending. Only
    pending signals are touched. Returns True only when this call changed the row.
    After a public lookup, supply the original ledger key and signal as expected.
    The comparison and update share one local writer transaction.
    """
    if type(signal_id) is not int or type(void) is not bool:
        raise ValueError("Expected an integer signal ID and boolean void flag")
    if settled_at is not None and settled_at.utcoffset() is None:
        raise ValueError("Expected a timezone-aware settlement timestamp")
    at = (settled_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if void:
        outcome, pnl, settlement_price = "void", 0.0, None
    else:
        try:
            if isinstance(settlement_price, bool):
                raise ValueError
            yes_value = Decimal(str(settlement_price))
        except (TypeError, ValueError, OverflowError, InvalidOperation):
            raise ValueError(f"settlement_price must be a number, got {settlement_price!r}") from None
        if not yes_value.is_finite() or not 0 <= yes_value <= 1:
            raise ValueError(f"settlement_price must be finite and in [0, 1], got {settlement_price!r}")
        settlement_price = float(yes_value)
    if expected is not None and ledger_identity() != expected[0]:
        raise ValueError("The paper ledger changed before settlement")
    with closing(get_connection()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute("SELECT * FROM signals WHERE id = ?", (signal_id,)).fetchmany(2)
        if len(rows) > 1:
            raise ValueError("Duplicate paper signal ID")
        row = rows[0] if rows else None
        if expected is not None and (
            not row or dict(row) != expected[1] or ledger_identity() != expected[0]
        ):
            raise ValueError("The paper signal changed before settlement")
        if not row or row["outcome"] != "pending":
            return False
        check_pending(row)

        if not void:
            payout = yes_value if row["side"] == "YES" else 1 - yes_value
            pnl = payout - Decimal(str(row["entry_price"]))
            outcome = "win" if pnl > 0 else "loss" if pnl < 0 else "push"

        change = conn.execute(
            """UPDATE signals
               SET outcome = ?, settlement_price = ?, pnl = ?, settled_at = ?
               WHERE id = ? AND outcome = 'pending'""",
            (outcome, settlement_price, float(round(pnl, 4)), at.isoformat(), signal_id),
        )
        if change.rowcount != 1 or (expected is not None and ledger_identity() != expected[0]):
            raise ValueError("The paper ledger changed during settlement")
        return True


def get_pending_signals() -> List[Dict]:
    with closing(get_connection()) as conn:
        rows = conn.execute("SELECT * FROM signals WHERE outcome = 'pending' ORDER BY timestamp")
        return [dict(r) for r in rows]


def _with_estimate(row: sqlite3.Row | dict) -> Dict:
    """Preserve historical gross fields and derive one-contract costs on read."""
    signal = dict(row)
    fee = net = None
    if signal["outcome"] == "void":
        fee = net = 0.0
    elif signal["outcome"] != "pending" and signal["pnl"] is not None:
        try:
            fee = taker_fee(1, signal["entry_price"])
            net = round(signal["pnl"] - fee, 4)
            if not math.isfinite(net):
                fee = net = None
        except (TypeError, ValueError):
            fee = net = None
    return dict(signal, estimated_fee=fee, estimated_net_pnl=net)


def get_all_signals() -> List[Dict]:
    with closing(get_connection()) as conn:
        rows = conn.execute("SELECT * FROM signals ORDER BY timestamp DESC")
        return [_with_estimate(r) for r in rows]


def get_stats() -> Dict[str, Any]:
    """Legacy raw statistics, including gross sums over available rows only.

    Use paper.review.read_report for checked performance. It replays each
    payout, rejects incomplete settlement fields and preserves subcents.
    """
    return summarize_signals(get_all_signals())


def summarize_signals(signals: List[Dict]) -> Dict[str, Any]:
    """Read the same snapshot as the ledger. Suppress incomplete net totals."""
    settled = [s for s in signals if s["outcome"] != "pending"]
    pending = len(signals) - len(settled)

    if not settled:
        return {
            "total_signals": pending,
            "settled": 0,
            "pending": pending,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "total_pnl": 0.0,
            "estimated_fees": 0.0,
            "estimated_net_pnl": 0.0,
            "avg_return": 0.0,
            "best_trade": 0.0,
            "worst_trade": 0.0,
        }

    wins = sum(1 for s in settled if s["outcome"] == "win")
    losses = sum(1 for s in settled if s["outcome"] == "loss")
    pnls = [s["pnl"] for s in settled if s["pnl"] is not None]
    total_pnl = sum(pnls)
    complete = all(s["estimated_net_pnl"] is not None for s in settled)

    return {
        "total_signals": len(settled) + pending,
        "settled": len(settled),
        "pending": pending,
        "wins": wins,
        "losses": losses,
        "win_rate": round(wins / (wins + losses) * 100, 1) if (wins + losses) else 0.0,
        "total_pnl": round(total_pnl, 2),
        "estimated_fees": round(sum(s["estimated_fee"] for s in settled), 2) if complete else None,
        "estimated_net_pnl": round(sum(s["estimated_net_pnl"] for s in settled), 4) if complete else None,
        "avg_return": round(total_pnl / len(settled), 4) if settled else 0.0,
        "best_trade": round(max(pnls), 4) if pnls else 0.0,
        "worst_trade": round(min(pnls), 4) if pnls else 0.0,
    }
