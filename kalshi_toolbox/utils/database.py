"""
Database manager for the Kalshi trading system.
"""

import aiosqlite
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import Optional, List, Dict

from kalshi_toolbox.utils.logging_setup import TradingLoggerMixin
from kalshi_toolbox.utils.balances import money_math
from kalshi_toolbox.utils.entry_receipts import EntryReceipt
from kalshi_toolbox.utils.exit_receipts import (
    ExitIntent, ExitReceipt, UNRESOLVED_EXIT_POSITION, contracts, validate_delta,
)
from kalshi_toolbox.utils.exit_fills import SaleFill, check_fills, persist_fills
from kalshi_toolbox.utils.order_evidence import identifier


@dataclass
class Market:
    """Represents a market in the database."""
    market_id: str
    title: str
    yes_price: float
    no_price: float
    volume: int
    expiration_ts: int
    category: str
    status: str
    last_updated: datetime
    has_position: bool = False

@dataclass
class Position:
    """Represents a trading position."""
    market_id: str
    side: str  # "YES" or "NO"
    entry_price: float
    quantity: int
    timestamp: datetime
    rationale: Optional[str] = None
    confidence: Optional[float] = None
    live: bool = False
    status: str = "open"  # open, closed, pending
    id: Optional[int] = None
    strategy: Optional[str] = None  # Strategy that created this position
    
    # Enhanced exit strategy fields
    stop_loss_price: Optional[float] = None
    take_profit_price: Optional[float] = None
    max_hold_hours: Optional[int] = None  # Maximum hours to hold position
    target_confidence_change: Optional[float] = None  # Exit if confidence drops by this amount
    exit_order_id: Optional[str] = None  # exit sell resting on the book, reconciled each cycle
    exit_order_filled: Optional[float] = None  # its fill count already recorded
    exit_order_read_failures: Optional[int] = None  # consecutive unreadable reads of it
    exit_request_id: Optional[str] = None  # latest durable attempt, retained across refusal

@dataclass
class TradeLog:
    """Represents a closed trade for logging and analysis."""
    market_id: str
    side: str
    entry_price: float
    exit_price: float
    quantity: int
    pnl: float
    entry_timestamp: datetime
    exit_timestamp: datetime
    rationale: str
    strategy: Optional[str] = None  # Strategy that created this trade
    id: Optional[int] = None

@dataclass
class LLMQuery:
    """Represents an LLM query and response for analysis."""
    timestamp: datetime
    strategy: str  # Which strategy made the query
    query_type: str  # Type of query (market_analysis, movement_prediction, etc.)
    market_id: Optional[str]  # Market being analyzed (if applicable)
    prompt: str  # The prompt sent to LLM
    response: str  # LLM response
    tokens_used: Optional[int] = None  # Tokens consumed
    cost_usd: Optional[float] = None  # Cost in USD
    confidence_extracted: Optional[float] = None  # Confidence if extracted
    decision_extracted: Optional[str] = None  # Decision if extracted
    id: Optional[int] = None


class DatabaseManager(TradingLoggerMixin):
    """Manages database operations for the trading system."""

    def __init__(self, db_path: str = "trading_system.db"):
        """Initialize database connection."""
        self.db_path = db_path
        self.logger.info("Initializing database manager")

    async def initialize(self) -> None:
        """Initialize database schema and run migrations."""
        # Ensure the parent directory exists (e.g. data/ on a fresh clone)
        import os
        db_dir = os.path.dirname(os.path.abspath(self.db_path))
        os.makedirs(db_dir, exist_ok=True)

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("BEGIN IMMEDIATE")
            await self._create_tables(db)
            await db.commit()
        self.logger.info("Database initialized successfully")

    async def _create_tables(self, db: aiosqlite.Connection) -> None:
        """Create all database tables."""
        
        await db.execute("""
            CREATE TABLE IF NOT EXISTS markets (
                market_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                yes_price REAL NOT NULL,
                no_price REAL NOT NULL,
                volume INTEGER NOT NULL,
                expiration_ts INTEGER NOT NULL,
                category TEXT NOT NULL,
                status TEXT NOT NULL,
                last_updated TEXT NOT NULL,
                has_position BOOLEAN NOT NULL DEFAULT 0
            )
        """)

        await db.execute("""
            CREATE TABLE IF NOT EXISTS positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                market_id TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                quantity INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                rationale TEXT,
                confidence REAL,
                live BOOLEAN NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'open',
                strategy TEXT,
                stop_loss_price REAL,
                take_profit_price REAL,
                max_hold_hours INTEGER,
                target_confidence_change REAL,
                exit_order_id TEXT,
                exit_order_filled REAL,
                exit_order_read_failures INTEGER,
                exit_request_id TEXT,
                UNIQUE(market_id, side)
            )
        """)

        # The first directional preview per market is only a proposal. It
        # cannot become a holding, a broker receipt or a realized return.
        await db.execute("""
            CREATE TABLE IF NOT EXISTS entry_previews (
                market_id TEXT PRIMARY KEY NOT NULL,
                side TEXT NOT NULL CHECK (side IN ('YES','NO')),
                intended_count INTEGER NOT NULL CHECK (intended_count > 0),
                limit_price TEXT NOT NULL,
                observed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Keep the request ID before the external call. These records survive
        # a later replacement of the one-row-per-market positions cache.
        await db.execute("""
            CREATE TABLE IF NOT EXISTS entry_receipts (
                position_id INTEGER PRIMARY KEY,
                client_order_id TEXT NOT NULL UNIQUE,
                market_id TEXT NOT NULL,
                side TEXT NOT NULL,
                requested_count INTEGER NOT NULL,
                limit_cents INTEGER NOT NULL,
                state TEXT NOT NULL CHECK (state IN
                    ('pending', 'review', 'rejected', 'unfilled', 'partial', 'filled')),
                order_id TEXT UNIQUE,
                fill_count TEXT,
                average_price TEXT,
                average_fee TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Request rows outlive the replaceable position cache. A later
        # acknowledgement cannot erase the original amount, limit or basis.
        await db.execute("""
            CREATE TABLE IF NOT EXISTS exit_receipts (
                client_order_id TEXT PRIMARY KEY NOT NULL,
                position_id INTEGER NOT NULL,
                market_id TEXT NOT NULL,
                side TEXT NOT NULL CHECK (side IN ('YES','NO')),
                entry_time TEXT NOT NULL,
                entry_price REAL NOT NULL,
                starting_quantity TEXT NOT NULL,
                requested_count TEXT NOT NULL,
                limit_cents INTEGER NOT NULL CHECK (limit_cents BETWEEN 1 AND 99),
                state TEXT NOT NULL CHECK (state IN ('pending','resting','terminal','rejected')),
                order_id TEXT UNIQUE,
                ioc INTEGER CHECK (ioc IN (0,1)),
                filled TEXT NOT NULL DEFAULT '0',
                remaining TEXT,
                proceeds TEXT NOT NULL DEFAULT '0',
                fees TEXT,
                fill_evidence TEXT NOT NULL DEFAULT 'legacy',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        await db.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS one_active_exit_per_market
                ON exit_receipts (market_id) WHERE state IN ('pending','resting')
        """)

        await db.execute("""
            CREATE TABLE IF NOT EXISTS exit_fills (
                fill_id TEXT PRIMARY KEY NOT NULL,
                client_order_id TEXT NOT NULL,
                order_id TEXT NOT NULL,
                trade_id TEXT NOT NULL,
                created TEXT NOT NULL,
                quantity TEXT NOT NULL,
                price TEXT NOT NULL,
                fee TEXT NOT NULL,
                is_taker INTEGER NOT NULL CHECK (is_taker IN (0,1))
            )
        """)
        await db.execute("CREATE INDEX IF NOT EXISTS exit_fill_request ON exit_fills(client_order_id)")

        await db.execute("""
            CREATE TABLE IF NOT EXISTS trade_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                market_id TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                quantity INTEGER NOT NULL,
                pnl REAL NOT NULL,
                entry_timestamp TEXT NOT NULL,
                exit_timestamp TEXT NOT NULL,
                rationale TEXT,
                strategy TEXT
            )
        """)

        await db.execute("""
            CREATE TABLE IF NOT EXISTS market_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                market_id TEXT NOT NULL,
                analysis_timestamp TEXT NOT NULL,
                decision_action TEXT NOT NULL,
                confidence REAL,
                cost_usd REAL NOT NULL,
                analysis_type TEXT NOT NULL DEFAULT 'standard'
            )
        """)

        await db.execute("""
            CREATE TABLE IF NOT EXISTS daily_cost_tracking (
                date TEXT PRIMARY KEY,
                total_ai_cost REAL NOT NULL DEFAULT 0.0,
                analysis_count INTEGER NOT NULL DEFAULT 0,
                decision_count INTEGER NOT NULL DEFAULT 0
            )
        """)

        await db.execute("""
            CREATE TABLE IF NOT EXISTS llm_queries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                strategy TEXT NOT NULL,
                query_type TEXT NOT NULL,
                market_id TEXT,
                prompt TEXT NOT NULL,
                response TEXT NOT NULL,
                tokens_used INTEGER,
                cost_usd REAL,
                confidence_extracted REAL,
                decision_extracted TEXT
            )
        """)

        # Add analysis_reports table for performance tracking
        await db.execute("""
            CREATE TABLE IF NOT EXISTS analysis_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                health_score REAL NOT NULL,
                critical_issues INTEGER DEFAULT 0,
                warnings INTEGER DEFAULT 0,
                action_items INTEGER DEFAULT 0,
                report_file TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Create indices for performance
        await db.execute("CREATE INDEX IF NOT EXISTS idx_market_analyses_market_id ON market_analyses(market_id)")
        await db.execute("CREATE INDEX IF NOT EXISTS idx_market_analyses_timestamp ON market_analyses(analysis_timestamp)")
        await db.execute("CREATE INDEX IF NOT EXISTS idx_daily_cost_date ON daily_cost_tracking(date)")
        
        # Run migrations to ensure schema is up to date
        await self._run_migrations(db)
        
        self.logger.info("Tables created or already exist.")

    async def _run_migrations(self, db: aiosqlite.Connection) -> None:
        """Run database migrations to ensure schema is up to date."""
        try:
            # Check if positions table has the new columns
            cursor = await db.execute("PRAGMA table_info(positions)")
            columns = await cursor.fetchall()
            column_names = [col[1] for col in columns]
            
            # Add missing columns for enhanced exit strategy
            if 'stop_loss_price' not in column_names:
                await db.execute("ALTER TABLE positions ADD COLUMN stop_loss_price REAL")
                self.logger.info("Added stop_loss_price column to positions table")
                
            if 'take_profit_price' not in column_names:
                await db.execute("ALTER TABLE positions ADD COLUMN take_profit_price REAL")
                self.logger.info("Added take_profit_price column to positions table")
                
            if 'max_hold_hours' not in column_names:
                await db.execute("ALTER TABLE positions ADD COLUMN max_hold_hours INTEGER")
                self.logger.info("Added max_hold_hours column to positions table")
                
            if 'target_confidence_change' not in column_names:
                await db.execute("ALTER TABLE positions ADD COLUMN target_confidence_change REAL")
                self.logger.info("Added target_confidence_change column to positions table")

            for col, typ in (("exit_order_id", "TEXT"), ("exit_order_filled", "REAL"),
                             ("exit_order_read_failures", "INTEGER"), ("exit_request_id", "TEXT")):
                if col not in column_names:
                    await db.execute(f"ALTER TABLE positions ADD COLUMN {col} {typ}")
                    self.logger.info(f"Added {col} column to positions table")

            if 'strategy' not in column_names:
                await db.execute("ALTER TABLE positions ADD COLUMN strategy TEXT")
                self.logger.info("Added strategy column to positions table")

            cursor = await db.execute("PRAGMA table_info(exit_receipts)")
            if 'fill_evidence' not in [col[1] for col in await cursor.fetchall()]:
                await db.execute(
                    "ALTER TABLE exit_receipts ADD COLUMN fill_evidence TEXT NOT NULL DEFAULT 'legacy'"
                )

            cursor = await db.execute("PRAGMA table_info(trade_logs)")
            if 'strategy' not in [col[1] for col in await cursor.fetchall()]:
                await db.execute("ALTER TABLE trade_logs ADD COLUMN strategy TEXT")
                self.logger.info("Added strategy column to trade_logs table")
                
            await db.commit()
            
        except Exception:
            self.logger.error("Error running migrations")
            raise

    async def upsert_markets(self, markets: List[Market]):
        """
        Upsert a list of markets into the database.
        
        Args:
            markets: A list of Market dataclass objects.
        """
        async with aiosqlite.connect(self.db_path) as db:
            # SQLite STRFTIME arguments needs to be a string
            # and asdict converts datetime to datetime object
            # so we need to convert it to string manually
            market_dicts = []
            for m in markets:
                market_dict = asdict(m)
                market_dict['last_updated'] = m.last_updated.isoformat()
                market_dicts.append(market_dict)

            await db.executemany("""
                INSERT INTO markets (market_id, title, yes_price, no_price, volume, expiration_ts, category, status, last_updated, has_position)
                VALUES (:market_id, :title, :yes_price, :no_price, :volume, :expiration_ts, :category, :status, :last_updated, :has_position)
                ON CONFLICT(market_id) DO UPDATE SET
                    title=excluded.title,
                    yes_price=excluded.yes_price,
                    no_price=excluded.no_price,
                    volume=excluded.volume,
                    expiration_ts=excluded.expiration_ts,
                    category=excluded.category,
                    status=excluded.status,
                    last_updated=excluded.last_updated,
                    has_position=excluded.has_position
            """, market_dicts)
            await db.commit()
            self.logger.info(f"Upserted {len(markets)} markets.")

    async def get_eligible_markets(self, volume_min: int, max_days_to_expiry: int) -> List[Market]:
        """
        Get markets that are eligible for trading.

        Args:
            volume_min: Minimum trading volume.
            max_days_to_expiry: Maximum days to expiration.
        
        Returns:
            A list of eligible markets.
        """
        now_ts = int(datetime.now().timestamp())
        max_expiry_ts = now_ts + (max_days_to_expiry * 24 * 60 * 60)

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("""
                SELECT * FROM markets
                WHERE
                    volume >= ? AND
                    expiration_ts > ? AND
                    expiration_ts <= ? AND
                    status = 'active' AND
                    has_position = 0
            """, (volume_min, now_ts, max_expiry_ts))
            rows = await cursor.fetchall()
            
            markets = []
            for row in rows:
                market_dict = dict(row)
                market_dict['last_updated'] = datetime.fromisoformat(market_dict['last_updated'])
                markets.append(Market(**market_dict))
            return markets

    async def get_markets_with_positions(self) -> set[str]:
        """
        Returns a set of market IDs that have associated open positions.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("""
                SELECT DISTINCT market_id FROM positions WHERE status IN ('open', 'pending')
            """)
            rows = await cursor.fetchall()
            return {row[0] for row in rows}

    async def is_position_opening_for_market(self, market_id: str) -> bool:
        """
        Checks if a position is currently being opened for a given market.
        This is to prevent race conditions where multiple workers try to open a position for the same market.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("""
                SELECT market_id FROM positions WHERE market_id = ? AND status = 'pending' LIMIT 1
            """, (market_id,))
            row = await cursor.fetchone()
            return row is not None

    async def get_open_non_live_positions(self) -> List[Position]:
        """
        Get all positions that are open and not live.
        
        Returns:
            A list of Position objects.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM positions WHERE status = 'open' AND live = 0")
            rows = await cursor.fetchall()
            
            positions = []
            for row in rows:
                position_dict = dict(row)
                position_dict['timestamp'] = datetime.fromisoformat(position_dict['timestamp'])
                positions.append(Position(**position_dict))
            return positions

    async def get_open_live_positions(self) -> List[Position]:
        """
        Get all positions that are open and live.
        
        Returns:
            A list of Position objects.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM positions WHERE status = 'open' AND live = 1")
            rows = await cursor.fetchall()
            
            positions = []
            for row in rows:
                position_dict = dict(row)
                position_dict['timestamp'] = datetime.fromisoformat(position_dict['timestamp'])
                positions.append(Position(**position_dict))
            return positions

    async def update_position_status(self, position_id: int, status: str):
        """
        Updates the status of a position.

        Args:
            position_id: The id of the position to update.
            status: The new status ('closed', 'voided').
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                UPDATE positions SET status = ? WHERE id = ?
                AND NOT EXISTS (SELECT 1 FROM exit_receipts r
                    WHERE r.position_id = positions.id AND r.state IN ('pending','resting'))
            """, (status, position_id))
            await db.commit()


    @staticmethod
    def _position_precondition(position_id: int, expected: Optional[Position]) -> tuple[str, tuple]:
        """Compare the receipt's original position in the UPDATE that acquires the write lock."""
        if expected is None:
            return "id = ?", (position_id,)
        if expected.id != position_id or expected.status != "open":
            raise ValueError("invalid position snapshot")
        return (
            "id = ? AND status = 'open' AND market_id = ? AND side = ? AND live = ? "
            "AND entry_price = ? AND timestamp = ? AND quantity = ? "
            "AND exit_order_id IS ? AND exit_order_filled IS ? "
            "AND exit_order_read_failures IS ? AND exit_request_id IS ?",
            (position_id, expected.market_id, expected.side, expected.live,
             expected.entry_price, expected.timestamp.isoformat(), expected.quantity,
             expected.exit_order_id, expected.exit_order_filled, expected.exit_order_read_failures,
             expected.exit_request_id),
        )

    @classmethod
    def _claim_precondition(cls, position: Position) -> tuple[str, tuple]:
        """Check the position and the decision inputs in the same write statement."""
        where, params = cls._position_precondition(position.id, position)
        return (
            where + " AND stop_loss_price IS ? AND take_profit_price IS ? "
            "AND max_hold_hours IS ? AND target_confidence_change IS ? "
            "AND confidence IS ? AND strategy IS ?",
            (*params, position.stop_loss_price, position.take_profit_price,
             position.max_hold_hours, position.target_confidence_change,
             position.confidence, position.strategy),
        )

    @staticmethod
    async def _has_open_request(db: aiosqlite.Connection) -> bool:
        """Check the whole ledger inside the same writer lock as the claim.

        Another market shares the account budget. A receipt can outlive a
        replaceable position, and legacy exits may have only a position marker.
        Reads, imports and settlement of existing requests remain available.
        """
        cursor = await db.execute(f"""
            SELECT 1 FROM entry_receipts
                WHERE state IS NULL OR state NOT IN ('filled','partial','unfilled','rejected')
            UNION ALL
            SELECT 1 FROM exit_receipts
                WHERE state IS NULL OR state NOT IN ('terminal','rejected')
            UNION ALL
            {UNRESOLVED_EXIT_POSITION}
            LIMIT 1
        """)
        return await cursor.fetchone() is not None

    async def begin_exit(self, position: Position, intent: ExitIntent) -> bool:
        """Claim a snapshot and the exact proposed order before any dispatch."""
        pending = intent.pending(position)
        where, params = self._claim_precondition(position)
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("BEGIN IMMEDIATE")
            if await self._has_open_request(db):
                return False
            result = await db.execute(f"""
                UPDATE positions SET exit_request_id = ?, exit_order_id = ?,
                    exit_order_read_failures = 0
                WHERE {where}
                  AND NOT EXISTS (SELECT 1 FROM positions p
                    WHERE p.market_id = positions.market_id AND p.id != positions.id
                      AND (p.status IN ('open','pending') OR p.exit_order_id IS NOT NULL))
                  AND NOT EXISTS (SELECT 1 FROM entry_receipts
                    WHERE client_order_id = ? OR (position_id = positions.id
                      AND state NOT IN ('filled','partial')))
                  AND (exit_request_id IS NULL OR EXISTS (SELECT 1 FROM exit_receipts
                    WHERE client_order_id = positions.exit_request_id
                      AND position_id = positions.id AND state IN ('terminal','rejected')))
            """, (intent.client_id, pending.exit_order_id, *params, intent.client_id))
            if result.rowcount != 1:
                return False
            await db.execute("""
                INSERT INTO exit_receipts (client_order_id, position_id, market_id, side,
                    entry_time, entry_price, starting_quantity, requested_count, limit_cents, state, ioc,
                    fill_evidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 1, 'aggregate')
            """, (intent.client_id, position.id, position.market_id, position.side,
                  position.timestamp.isoformat(), position.entry_price, str(position.quantity),
                  str(intent.requested), intent.limit_cents))
            await db.commit()
            return True

    async def get_exit_receipt(self, client_id: str) -> Optional[Dict]:
        """Read the saved terms of one local exit request without changing state."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM exit_receipts WHERE client_order_id = ?", (client_id,)
            )
            row = await cursor.fetchone()
            return dict(row) if row else None

    async def finish_exit(self, position: Position, intent: ExitIntent, receipt: ExitReceipt,
                          reason: str = "sell", *, fills: Optional[tuple[SaleFill, ...]] = None) -> bool:
        """Commit verified cumulative amounts, the sold increment and position together."""
        where, params = self._position_precondition(position.id, position)
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("BEGIN IMMEDIATE")
            cursor = await db.execute("SELECT * FROM exit_receipts WHERE client_order_id = ?",
                                      (intent.client_id,))
            row = await cursor.fetchone()
            if row is None or row["state"] not in ("pending", "resting"):
                return False
            sold, proceeds = validate_delta(position, dict(row), intent, receipt)
            if fills is None:
                if row["state"] != "pending":
                    raise ValueError("missing fills for a previously acknowledged order")
            else:
                check_fills(dict(row), fills, receipt)
            evidence = await persist_fills(db, intent.client_id, fills, row["fill_evidence"])
            context = money_math()
            remaining = context.subtract(Decimal(str(position.quantity)), sold)
            stored_qty = contracts(remaining or position.quantity)
            active = receipt.state == "resting"
            updated = await db.execute(f"""
                UPDATE positions SET status = ?, quantity = ?, exit_order_id = ?,
                    exit_order_filled = ?, exit_order_read_failures = 0
                WHERE {where} AND NOT EXISTS (
                    SELECT 1 FROM positions p WHERE p.id != positions.id AND p.exit_order_id = ?
                ) AND NOT EXISTS (SELECT 1 FROM entry_receipts WHERE order_id = ?)
            """, ("open" if remaining else "closed", float(stored_qty),
                  receipt.order_id if active else None,
                  float(receipt.filled) if active else None,
                  *params, receipt.order_id, receipt.order_id))
            if updated.rowcount != 1:
                return False
            result = await db.execute("""
                UPDATE exit_receipts SET state = ?, order_id = ?, ioc = COALESCE(?, ioc), filled = ?,
                    remaining = ?, proceeds = ?, fees = ?, fill_evidence = ?, updated_at = CURRENT_TIMESTAMP
                WHERE client_order_id = ? AND state IN ('pending', 'resting')
            """, (receipt.state, receipt.order_id, receipt.ioc, format(receipt.filled, "f"),
                  format(receipt.remaining, "f"), format(receipt.proceeds, "f"),
                  format(receipt.fees, "f") if receipt.fees is not None else None,
                  evidence, intent.client_id))
            if result.rowcount != 1:
                return False
            if sold:
                label = reason if reason in ("stop_loss", "profit_take", "resting", "take_profit") else "sell"
                if remaining and receipt.ioc:
                    label = f"partial IOC fill ({label})"
                elif remaining and receipt.state == "resting":
                    label = f"partial fill ({label})"
                # Average prices can repeat indefinitely. Keep the ratio exact
                # until the final conversion for the legacy REAL column.
                average = Fraction(proceeds) / Fraction(sold)
                cost = context.multiply(Decimal(str(position.entry_price)), sold)
                await self._insert_trade(db, TradeLog(
                    market_id=position.market_id, side=position.side, entry_price=position.entry_price,
                    exit_price=float(average), quantity=float(sold),
                    pnl=float(context.subtract(proceeds, cost)),
                    entry_timestamp=position.timestamp, exit_timestamp=datetime.now(),
                    rationale=f"Gross sale, fees separate | EXIT: {label}", strategy=None,
                ))
            await db.commit()
            return True

    @staticmethod
    async def _insert_trade(db: aiosqlite.Connection, trade: TradeLog) -> None:
        values = asdict(trade)
        values["entry_timestamp"] = trade.entry_timestamp.isoformat()
        values["exit_timestamp"] = trade.exit_timestamp.isoformat()
        await db.execute("""
            INSERT INTO trade_logs (market_id, side, entry_price, exit_price, quantity, pnl,
                                    entry_timestamp, exit_timestamp, rationale, strategy)
            VALUES (:market_id, :side, :entry_price, :exit_price, :quantity, :pnl,
                    :entry_timestamp, :exit_timestamp, :rationale, :strategy)
        """, values)

    async def set_exit_order(self, position_id: int, order_id: Optional[str],
                             filled: Optional[float], read_failures: int = 0, *,
                             expected: Optional[Position] = None) -> bool:
        """Store or clear a resting exit. A stale snapshot cannot replace a newer one."""
        where, params = self._position_precondition(position_id, expected)
        async with aiosqlite.connect(self.db_path) as db:
            result = await db.execute(
                "UPDATE positions SET exit_order_id = ?, exit_order_filled = ?, "
                f"exit_order_read_failures = ? WHERE {where} "
                "AND (exit_request_id IS NULL OR (exit_order_id IS ? AND exit_order_filled IS ?))",
                (order_id, filled, read_failures, *params, order_id, filled),
            )
            await db.commit()
            return result.rowcount == 1

    async def record_partial_exit(self, position_id: int, trade_log: TradeLog, remaining: float,
                                  *, expected: Optional[Position] = None, **columns) -> bool:
        """Log the sold part of a position and shrink it to what remains, in one transaction.

        ``columns`` (status, exit_order_id, exit_order_filled, exit_order_read_failures)
        are set in the same update. When another worker has already changed
        the expected row, return False without writing a trade log.
        """
        if set(columns) - {"status", "exit_order_id", "exit_order_filled",
                           "exit_order_read_failures"}:
            raise ValueError(f"record_partial_exit cannot set {sorted(columns)}")
        where, params = self._position_precondition(position_id, expected)
        async with aiosqlite.connect(self.db_path) as db:
            # Active ledgered exits must commit through finish_exit.
            where += (" AND NOT EXISTS (SELECT 1 FROM exit_receipts r "
                      "WHERE r.position_id = positions.id AND r.state IN ('pending','resting'))")
            sets = "".join(f", {c} = ?" for c in columns)
            result = await db.execute(f"UPDATE positions SET quantity = ?{sets} WHERE {where}",
                                      (remaining, *columns.values(), *params))
            if result.rowcount != 1:
                await db.rollback()
                return False
            await self._insert_trade(db, trade_log)
            await db.commit()
            self.logger.info("Recorded position update and sale together.")
            return True

    async def get_position_by_market_id(self, market_id: str) -> Optional[Position]:
        """
        Get a position by market ID.
        
        Args:
            market_id: The ID of the market.
            
        Returns:
            A Position object if found, otherwise None.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM positions WHERE market_id = ? AND status = 'open' LIMIT 1", (market_id,))
            row = await cursor.fetchone()
            if row:
                position_dict = dict(row)
                position_dict['timestamp'] = datetime.fromisoformat(position_dict['timestamp'])
                return Position(**position_dict)
            return None

    async def get_position_by_market_and_side(self, market_id: str, side: str) -> Optional[Position]:
        """
        Get a position by market ID and side.
        
        Args:
            market_id: The ID of the market.
            side: The side of the position ('YES' or 'NO').

        Returns:
            A Position object if found, otherwise None.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM positions WHERE market_id = ? AND side = ? AND status = 'open'", 
                (market_id, side)
            )
            row = await cursor.fetchone()
            if row:
                position_dict = dict(row)
                position_dict['timestamp'] = datetime.fromisoformat(position_dict['timestamp'])
                return Position(**position_dict)
            return None

    async def add_trade_log(self, trade_log: TradeLog) -> None:
        """
        Add a trade log entry.
        
        Args:
            trade_log: The trade log to add.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await self._insert_trade(db, trade_log)
            await db.commit()
            self.logger.info("Added trade log.")

    async def get_performance_by_strategy(self) -> Dict[str, Dict]:
        """
        Get performance metrics broken down by strategy.
        
        Returns:
            Dictionary with strategy names as keys and performance metrics as values.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            
            # Check if strategy column exists in trade_logs
            cursor = await db.execute("PRAGMA table_info(trade_logs)")
            columns = await cursor.fetchall()
            column_names = [col[1] for col in columns]
            has_strategy_in_trades = 'strategy' in column_names
            
            completed_stats = []
            
            if has_strategy_in_trades:
                # Get stats from completed trades (trade_logs)
                cursor = await db.execute("""
                    SELECT 
                        strategy,
                        COUNT(*) as trade_count,
                        SUM(pnl) as total_pnl,
                        AVG(pnl) as avg_pnl,
                        SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as winning_trades,
                        SUM(CASE WHEN pnl <= 0 THEN 1 ELSE 0 END) as losing_trades,
                        MAX(pnl) as best_trade,
                        MIN(pnl) as worst_trade
                    FROM trade_logs 
                    WHERE strategy IS NOT NULL
                    GROUP BY strategy
                """)
                completed_stats = await cursor.fetchall()
            else:
                # If no strategy column, create a generic entry
                cursor = await db.execute("""
                    SELECT 
                        'legacy_trades' as strategy,
                        COUNT(*) as trade_count,
                        SUM(pnl) as total_pnl,
                        AVG(pnl) as avg_pnl,
                        SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as winning_trades,
                        SUM(CASE WHEN pnl <= 0 THEN 1 ELSE 0 END) as losing_trades,
                        MAX(pnl) as best_trade,
                        MIN(pnl) as worst_trade
                    FROM trade_logs
                """)
                result = await cursor.fetchone()
                if result and result['trade_count'] > 0:
                    completed_stats = [result]
            
            # Check if strategy column exists in positions
            cursor = await db.execute("PRAGMA table_info(positions)")
            columns = await cursor.fetchall()
            column_names = [col[1] for col in columns]
            has_strategy_in_positions = 'strategy' in column_names
            
            open_stats = []
            
            if has_strategy_in_positions:
                # Get current open positions by strategy
                cursor = await db.execute("""
                    SELECT 
                        strategy,
                        COUNT(*) as open_positions,
                        SUM(quantity * entry_price) as capital_deployed
                    FROM positions 
                    WHERE status = 'open' AND strategy IS NOT NULL
                    GROUP BY strategy
                """)
                open_stats = await cursor.fetchall()
            else:
                # If no strategy column, create a generic entry
                cursor = await db.execute("""
                    SELECT 
                        'legacy_positions' as strategy,
                        COUNT(*) as open_positions,
                        SUM(quantity * entry_price) as capital_deployed
                    FROM positions 
                    WHERE status = 'open'
                """)
                result = await cursor.fetchone()
                if result and result['open_positions'] > 0:
                    open_stats = [result]
            
            # Combine the results
            performance = {}
            
            # Add completed trade stats
            for row in completed_stats:
                strategy = row['strategy'] or 'unknown'
                win_rate = (row['winning_trades'] / row['trade_count']) * 100 if row['trade_count'] > 0 else 0
                
                performance[strategy] = {
                    'completed_trades': row['trade_count'],
                    'total_pnl': row['total_pnl'],
                    'avg_pnl_per_trade': row['avg_pnl'],
                    'win_rate_pct': win_rate,
                    'winning_trades': row['winning_trades'],
                    'losing_trades': row['losing_trades'],
                    'best_trade': row['best_trade'],
                    'worst_trade': row['worst_trade'],
                    'open_positions': 0,
                    'capital_deployed': 0.0
                }
            
            # Add open position stats
            for row in open_stats:
                strategy = row['strategy'] or 'unknown'
                if strategy not in performance:
                    performance[strategy] = {
                        'completed_trades': 0,
                        'total_pnl': 0.0,
                        'avg_pnl_per_trade': 0.0,
                        'win_rate_pct': 0.0,
                        'winning_trades': 0,
                        'losing_trades': 0,
                        'best_trade': 0.0,
                        'worst_trade': 0.0,
                        'open_positions': 0,
                        'capital_deployed': 0.0
                    }
                
                performance[strategy]['open_positions'] = row['open_positions']
                performance[strategy]['capital_deployed'] = row['capital_deployed']
            
            return performance

    async def log_llm_query(self, llm_query: LLMQuery) -> None:
        """Log an LLM query and response for analysis."""
        try:
            query_dict = asdict(llm_query)
            query_dict['timestamp'] = llm_query.timestamp.isoformat()
            
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("""
                    INSERT INTO llm_queries (
                        timestamp, strategy, query_type, market_id, prompt, response,
                        tokens_used, cost_usd, confidence_extracted, decision_extracted
                    ) VALUES (
                        :timestamp, :strategy, :query_type, :market_id, :prompt, :response,
                        :tokens_used, :cost_usd, :confidence_extracted, :decision_extracted
                    )
                """, query_dict)
                await db.commit()
                
        except Exception:
            self.logger.error("Error logging LLM query")

    async def get_llm_queries(
        self, 
        strategy: Optional[str] = None,
        hours_back: int = 24,
        limit: int = 100
    ) -> List[LLMQuery]:
        """Get recent LLM queries, optionally filtered by strategy."""
        try:
            cutoff_time = datetime.now() - timedelta(hours=hours_back)
            
            async with aiosqlite.connect(self.db_path) as db:
                db.row_factory = aiosqlite.Row
                
                # Check if llm_queries table exists
                cursor = await db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='llm_queries'")
                table_exists = await cursor.fetchone()
                
                if not table_exists:
                    self.logger.info("LLM queries table doesn't exist yet - will be created on first query")
                    return []
                
                if strategy:
                    cursor = await db.execute("""
                        SELECT * FROM llm_queries 
                        WHERE strategy = ? AND timestamp >= ?
                        ORDER BY timestamp DESC LIMIT ?
                    """, (strategy, cutoff_time.isoformat(), limit))
                else:
                    cursor = await db.execute("""
                        SELECT * FROM llm_queries 
                        WHERE timestamp >= ?
                        ORDER BY timestamp DESC LIMIT ?
                    """, (cutoff_time.isoformat(), limit))
                
                rows = await cursor.fetchall()
                
                queries = []
                for row in rows:
                    query_dict = dict(row)
                    query_dict['timestamp'] = datetime.fromisoformat(query_dict['timestamp'])
                    queries.append(LLMQuery(**query_dict))
                
                return queries
                
        except Exception as e:
            self.logger.error(f"Error getting LLM queries: {e}")
            return []

    async def get_llm_stats_by_strategy(self) -> Dict[str, Dict]:
        """Get LLM usage statistics by strategy."""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                db.row_factory = aiosqlite.Row
                
                # Check if llm_queries table exists
                cursor = await db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='llm_queries'")
                table_exists = await cursor.fetchone()
                
                if not table_exists:
                    self.logger.info("LLM queries table doesn't exist yet - will be created on first query")
                    return {}
                
                cursor = await db.execute("""
                    SELECT 
                        strategy,
                        COUNT(*) as query_count,
                        SUM(tokens_used) as total_tokens,
                        SUM(cost_usd) as total_cost,
                        AVG(confidence_extracted) as avg_confidence,
                        MIN(timestamp) as first_query,
                        MAX(timestamp) as last_query
                    FROM llm_queries 
                    WHERE timestamp >= datetime('now', '-7 days')
                    GROUP BY strategy
                """)
                
                rows = await cursor.fetchall()
                
                stats = {}
                for row in rows:
                    stats[row['strategy']] = {
                        'query_count': row['query_count'],
                        'total_tokens': row['total_tokens'] or 0,
                        'total_cost': row['total_cost'] or 0.0,
                        'avg_confidence': row['avg_confidence'] or 0.0,
                        'first_query': row['first_query'],
                        'last_query': row['last_query']
                    }
                
                return stats
                
        except Exception as e:
            self.logger.error(f"Error getting LLM stats: {e}")
            return {}

    async def close(self):
        """Close database connections (no-op for aiosqlite)."""
        # aiosqlite doesn't require explicit closing of connections
        # since we use context managers, but we provide this method
        # for compatibility with other code that expects it
        pass

    async def record_market_analysis(
        self, 
        market_id: str, 
        decision_action: str, 
        confidence: float, 
        cost_usd: float,
        analysis_type: str = 'standard'
    ) -> None:
        """Record that a market was analyzed to prevent duplicate analysis."""
        now = datetime.now().isoformat()
        today = datetime.now().strftime('%Y-%m-%d')
        
        async with aiosqlite.connect(self.db_path) as db:
            # Record the analysis
            await db.execute("""
                INSERT INTO market_analyses (market_id, analysis_timestamp, decision_action, confidence, cost_usd, analysis_type)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (market_id, now, decision_action, confidence, cost_usd, analysis_type))
            
            # Update daily counts. total_ai_cost is not touched here: the AI
            # clients record each request's actual cost (upsert_daily_cost), so
            # adding this estimate too would count the same spend twice.
            await db.execute("""
                INSERT INTO daily_cost_tracking (date, total_ai_cost, analysis_count, decision_count)
                VALUES (?, 0.0, 1, ?)
                ON CONFLICT(date) DO UPDATE SET
                    analysis_count = analysis_count + 1,
                    decision_count = decision_count + excluded.decision_count
            """, (today, 1 if decision_action != 'SKIP' else 0))
            
            await db.commit()

    async def was_recently_analyzed(self, market_id: str, hours: int = 6) -> bool:
        """Check if market was analyzed within the specified hours."""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        cutoff_str = cutoff_time.isoformat()
        
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute("""
                SELECT COUNT(*) FROM market_analyses 
                WHERE market_id = ? AND analysis_timestamp > ?
            """, (market_id, cutoff_str))
            count = (await cursor.fetchone())[0]
            return count > 0

    async def get_daily_ai_cost(self, date: str = None) -> float:
        """Get total AI cost for a specific date (defaults to today)."""
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')
        
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute("""
                SELECT total_ai_cost FROM daily_cost_tracking WHERE date = ?
            """, (date,))
            row = await cursor.fetchone()
            return row[0] if row else 0.0

    async def upsert_daily_cost(self, cost: float, date: str = None) -> None:
        """
        Increment the daily AI cost total in the database.

        Called by xAI/OpenRouter clients after every API request so that the
        dashboard and evaluate job always reflect real spending — not just the
        in-memory pickle tracker.

        Args:
            cost: Cost in USD to add to today's total.
            date:  Date string (YYYY-MM-DD). Defaults to today.
        """
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')
        try:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("""
                    INSERT INTO daily_cost_tracking (date, total_ai_cost, analysis_count, decision_count)
                    VALUES (?, ?, 1, 0)
                    ON CONFLICT(date) DO UPDATE SET
                        total_ai_cost = total_ai_cost + excluded.total_ai_cost,
                        analysis_count = analysis_count + 1
                """, (date, cost))
                await db.commit()
        except Exception:
            self.logger.error("Failed to upsert daily cost")

    async def get_market_analysis_count_today(self, market_id: str) -> int:
        """Get number of times market was analyzed today."""
        today = datetime.now().strftime('%Y-%m-%d')
        
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute("""
                SELECT COUNT(*) FROM market_analyses 
                WHERE market_id = ? AND DATE(analysis_timestamp) = ?
            """, (market_id, today))
            count = (await cursor.fetchone())[0]
            return count

    async def get_all_trade_logs(self) -> List[TradeLog]:
        """
        Get all trade logs from the database.
        
        Returns:
            A list of TradeLog objects.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM trade_logs")
            rows = await cursor.fetchall()
            
            logs = []
            for row in rows:
                log_dict = dict(row)
                log_dict['entry_timestamp'] = datetime.fromisoformat(log_dict['entry_timestamp'])
                log_dict['exit_timestamp'] = datetime.fromisoformat(log_dict['exit_timestamp'])
                logs.append(TradeLog(**log_dict))
            return logs

    async def record_entry_preview(self, position: Position) -> bool:
        """Keep one fresh proposal per market without claiming a position."""
        if (
            position.live is not False or position.status != "open"
            or any(field is not None for field in (
                position.id, position.exit_order_id, position.exit_request_id,
                position.exit_order_filled, position.exit_order_read_failures,
            ))
            or position.side not in ("YES", "NO")
            or type(position.quantity) is not int or not 0 < position.quantity < 2**63
            or type(position.entry_price) not in (int, float) or not 0 < position.entry_price < 1
        ):
            return False
        try:
            market = identifier(position.market_id)
        except ValueError:
            return False
        terms = (market, position.side, position.quantity, str(position.entry_price), market)
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute("""
                INSERT INTO entry_previews (market_id, side, intended_count, limit_price)
                SELECT ?, ?, ?, ? WHERE NOT EXISTS (
                    SELECT 1 FROM positions WHERE market_id = ? AND status != 'voided'
                )
                ON CONFLICT(market_id) DO NOTHING
            """, terms)
            await db.commit()
            return cursor.rowcount == 1

    async def begin_entry(self, position: Position, client_order_id: str, limit_cents: int) -> bool:
        """Claim an unchanged row only when the shared budget has no open request."""
        where, params = self._claim_precondition(position)
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("BEGIN IMMEDIATE")
            if await self._has_open_request(db):
                return False
            cursor = await db.execute(f"""
                INSERT OR IGNORE INTO entry_receipts
                    (position_id, client_order_id, market_id, side, requested_count, limit_cents, state)
                SELECT id, ?, market_id, side, quantity, ?, 'pending'
                FROM positions WHERE {where}
                    AND live = 0 AND exit_request_id IS NULL AND exit_order_id IS NULL
                    AND exit_order_filled IS NULL AND exit_order_read_failures IS NULL
                    AND NOT EXISTS (SELECT 1 FROM positions p
                        WHERE p.market_id = positions.market_id AND p.id != positions.id
                          AND (p.status NOT IN ('closed','voided') OR p.exit_order_id IS NOT NULL))
                    AND NOT EXISTS (SELECT 1 FROM exit_receipts e WHERE e.client_order_id = ?)
            """, (client_order_id, limit_cents, *params, client_order_id))
            await db.commit()
            return cursor.rowcount == 1

    async def finish_entry(self, position_id: int, client_order_id: str, receipt: EntryReceipt,
                           *, expected: Optional[Position] = None,
                           limit_cents: Optional[int] = None) -> bool:
        """Acknowledge only after commit. Changed evidence leaves a pending hold."""
        identifier(client_order_id)
        if type(position_id) is not int or position_id <= 0 or type(receipt) is not EntryReceipt:
            raise ValueError("Invalid entry claim or receipt")
        if expected is None:
            if receipt.state in ("partial", "filled") or limit_cents is not None:
                raise ValueError("A fill needs the original entry proposal and limit")
        elif (expected.id != position_id or type(limit_cents) is not int
              or not 1 <= limit_cents <= 99):
            raise ValueError("Invalid entry claim")
        terms = ((expected.market_id, expected.side, expected.quantity)
                 if expected is not None else (None, None, None))
        async with aiosqlite.connect(self.db_path) as db:
            # Read the durable request under the writer lock. Even a nonfill
            # without a position snapshot can release the shared hold.
            await db.execute("BEGIN IMMEDIATE")
            cursor = await db.execute("""
                SELECT requested_count, limit_cents FROM entry_receipts
                WHERE position_id = ? AND client_order_id = ? AND state = 'pending'
            """, (position_id, client_order_id))
            saved = await cursor.fetchone()
            if saved is None:
                raise RuntimeError("Entry receipt is missing or has already changed")
            receipt.check(*saved)
            cursor = await db.execute("""
                UPDATE entry_receipts
                SET state = ?, order_id = ?, fill_count = ?, average_price = ?,
                    average_fee = ?, updated_at = CURRENT_TIMESTAMP
                WHERE position_id = ? AND client_order_id = ? AND state = 'pending'
                    AND order_id IS NULL AND fill_count IS NULL
                    AND average_price IS NULL AND average_fee IS NULL
                    AND (? IS NULL OR (limit_cents = ? AND market_id = ?
                                       AND side = ? AND requested_count = ?))
                    AND NOT EXISTS (SELECT 1 FROM exit_receipts
                        WHERE order_id = ? OR client_order_id = ?)
            """, (receipt.state, receipt.order_id, receipt.fill_count, receipt.average_price,
                  receipt.average_fee, position_id, client_order_id,
                  limit_cents, limit_cents, *terms, receipt.order_id, client_order_id))
            if cursor.rowcount != 1:
                raise RuntimeError("Entry receipt is missing or has already changed")
            if receipt.state in ("filled", "partial"):
                where, params = self._claim_precondition(expected)
                cursor = await db.execute(f"""
                    UPDATE positions SET live = 1, quantity = ?, entry_price = ?
                    WHERE {where} AND live = 0
                      AND EXISTS (
                        SELECT 1 FROM entry_receipts r WHERE r.position_id = positions.id
                        AND r.market_id = positions.market_id AND r.side = positions.side
                        AND r.requested_count = positions.quantity
                      )
                """, (receipt.fill_count, receipt.average_price, *params))
                if cursor.rowcount != 1:
                    raise RuntimeError("Entry position changed while awaiting confirmation")
            await db.commit()
            return True

    async def void_stale_entry(self, position_id: int) -> bool:
        """A flat snapshot alone cannot resolve an interrupted order submission."""
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute("""
                UPDATE positions SET status = 'voided'
                WHERE id = ? AND live = 0 AND status = 'open'
                AND NOT EXISTS (
                    SELECT 1 FROM entry_receipts
                    WHERE position_id = ? AND state NOT IN ('unfilled', 'rejected')
                )
            """, (position_id, position_id))
            await db.commit()
            return cursor.rowcount == 1

    async def update_position_to_live(self, position_id: int, entry_price: float):
        """
        Updates the status and entry price of a position after it has been executed.

        Args:
            position_id: The ID of the position to update.
            entry_price: The actual entry price from the exchange.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                UPDATE positions 
                SET live = 1, entry_price = ?
                WHERE id = ?
            """, (entry_price, position_id))
            await db.commit()
        self.logger.info("Updated local position status.")

    async def add_position(self, position: Position, *, reserve_market: bool = False) -> Optional[int]:
        """
        Adds a new position to the database, if one doesn't already exist for the same market and side.
        
        Args:
            position: The position to add.
            reserve_market: A directional entry must exclude both sides of the market.
        
        Returns:
            The ID of the newly inserted position, or None if a position already exists.
        """
        async with aiosqlite.connect(self.db_path) as db:
            # Serialize the market reservation with replacement. Imports stay per side.
            await db.execute("BEGIN IMMEDIATE")
            if reserve_market and await self._has_open_request(db):
                return None
            cursor = await db.execute("""
                SELECT 1 FROM positions p WHERE p.market_id = ? AND (? OR p.side = ?)
                AND (p.status NOT IN ('closed', 'voided') OR p.exit_order_id IS NOT NULL OR EXISTS (
                    SELECT 1 FROM exit_receipts e
                    WHERE e.position_id = p.id AND e.state IN ('pending','resting')
                ) OR EXISTS (
                    SELECT 1 FROM entry_receipts r
                    WHERE r.position_id = p.id AND r.state IN ('pending', 'review')
                ))
            """, (position.market_id, reserve_market, position.side))
            if await cursor.fetchone():
                return None
            position_dict = asdict(position)
            # aiosqlite does not support dataclasses with datetime objects
            position_dict['timestamp'] = position.timestamp.isoformat()

            cursor = await db.execute("""
                INSERT OR REPLACE INTO positions (market_id, side, entry_price, quantity, timestamp, rationale, confidence, live, status, strategy, stop_loss_price, take_profit_price, max_hold_hours, target_confidence_change)
                VALUES (:market_id, :side, :entry_price, :quantity, :timestamp, :rationale, :confidence, :live, :status, :strategy, :stop_loss_price, :take_profit_price, :max_hold_hours, :target_confidence_change)
            """, position_dict)
            
            # Set has_position to True for the market
            await db.execute("UPDATE markets SET has_position = 1 WHERE market_id = ?", (position.market_id,))
            await db.commit()

            self.logger.info("Saved a local position.")
            return cursor.lastrowid

    async def get_open_positions(self) -> List[Position]:
        """Get all open positions."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM positions WHERE status = 'open'")
            rows = await cursor.fetchall()
            
            positions = []
            for row in rows:
                position_dict = dict(row)
                position_dict['timestamp'] = datetime.fromisoformat(position_dict['timestamp'])
                positions.append(Position(**position_dict))
            return positions

if __name__ == "__main__":
    import asyncio
    import os

    async def _init():
        db_path = os.getenv("DB_PATH", "trading_system.db")
        manager = DatabaseManager(db_path=db_path)
        await manager.initialize()
        print(f"✅ Database initialized at {os.path.abspath(db_path)}")
        print("   Tables: markets, positions, trade_logs, market_analyses, daily_cost_tracking, llm_queries, analysis_reports")

    asyncio.run(_init())
