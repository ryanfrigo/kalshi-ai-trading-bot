"""
Database manager for the Kalshi trading system.
"""

import aiosqlite
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import Optional, List, Dict

from kalshi_toolbox.utils.entry_receipts import EntryReceipt, entry_receipt
from kalshi_toolbox.utils.logging_setup import TradingLoggerMixin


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

def owner_managed(position: Position) -> bool:
    """A known import or mixed holding must never be adopted by an exit job.

    The absence of a label is not independent proof of ownership.
    """
    strategy = str(getattr(position, "strategy", "") or "").strip().casefold()
    reason = str(getattr(position, "rationale", "") or "").strip().casefold()
    return strategy in {"manual", "manual_sync", "external", "mixed", "imported", "unknown"} or (
        reason == "synced from kalshi"
    )


def entry_candidate(position: Position, *, reserved: bool) -> bool:
    return (
        isinstance(position, Position) and not owner_managed(position)
        and (type(position.id) is int and 0 < position.id < 2**63 if reserved else position.id is None)
        and type(position.live) in (bool, int) and position.live == 0
        and position.status == "open"
        and isinstance(position.market_id, str) and 0 < len(position.market_id) <= 255
        and position.market_id.isascii() and position.market_id.isprintable()
        and " " not in position.market_id
        and position.side in ("YES", "NO")
        and type(position.quantity) is int and 0 < position.quantity < 2**53
        and type(position.entry_price) in (int, float) and 0 < position.entry_price < 1
        and isinstance(position.timestamp, datetime)
        and position.exit_order_id is position.exit_order_filled is position.exit_order_read_failures is None
    )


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
            await self._create_tables(db)
            await self._run_migrations(db)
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
                UNIQUE(market_id, side)
            )
        """)

        # Proposed prices and counts are never exchange inventory.
        await db.execute("""
            CREATE TABLE IF NOT EXISTS entry_previews (
                market_id TEXT PRIMARY KEY NOT NULL,
                side TEXT NOT NULL CHECK (side IN ('YES','NO')),
                intended_count INTEGER NOT NULL CHECK (intended_count > 0),
                limit_price TEXT NOT NULL,
                observed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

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
                             ("exit_order_read_failures", "INTEGER")):
                if col not in column_names:
                    await db.execute(f"ALTER TABLE positions ADD COLUMN {col} {typ}")
                    self.logger.info(f"Added {col} column to positions table")

            if 'strategy' not in column_names:
                await db.execute("ALTER TABLE positions ADD COLUMN strategy TEXT")
                self.logger.info("Added strategy column to positions table")

            cursor = await db.execute("PRAGMA table_info(trade_logs)")
            if 'strategy' not in [col[1] for col in await cursor.fetchall()]:
                await db.execute("ALTER TABLE trade_logs ADD COLUMN strategy TEXT")
                self.logger.info("Added strategy column to trade_logs table")
                
            await db.commit()
            
        except Exception as e:
            self.logger.error(f"Error running migrations: {e}")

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
        # Ingestion refreshes active markets only. A row it stopped refreshing has
        # probably closed. One pass can take 16+ minutes, plus the wait between passes.
        refreshed_after = (datetime.now() - timedelta(minutes=60)).isoformat()

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("""
                SELECT * FROM markets
                WHERE
                    volume >= ? AND
                    expiration_ts > ? AND
                    expiration_ts <= ? AND
                    status = 'active' AND
                    has_position = 0 AND
                    last_updated >= ?
            """, (volume_min, now_ts, max_expiry_ts, refreshed_after))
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
                UPDATE positions SET status = ? WHERE id = ? AND status != 'pending'
                  AND (? != 'voided' OR live = 0)
            """, (status, position_id, status))
            await db.commit()
            self.logger.info(f"Updated position {position_id} status to {status}.")

    @staticmethod
    async def _matches_exit(db, position_id: int, expected: Position) -> bool:
        """Compare ownership, position and the cumulative fill inside the write lock."""
        if (expected.id != position_id or expected.status != "open"
                or expected.live != 1 or owner_managed(expected)):
            return False
        cursor = await db.execute("""
            SELECT 1 FROM positions
            WHERE id = ? AND status = 'open' AND live = 1
              AND market_id = ? AND side = ? AND quantity = ? AND entry_price = ?
              AND timestamp = ? AND strategy IS ? AND rationale IS ?
              AND exit_order_id IS ? AND exit_order_filled IS ?
              AND exit_order_read_failures IS ?
              AND NOT EXISTS (
                  SELECT 1 FROM positions p WHERE p.market_id = positions.market_id
                    AND p.id != positions.id
                    AND (p.status NOT IN ('closed', 'voided') OR p.exit_order_id IS NOT NULL)
              )
        """, (position_id, expected.market_id, expected.side, expected.quantity,
              expected.entry_price, expected.timestamp.isoformat(), expected.strategy,
              expected.rationale, expected.exit_order_id, expected.exit_order_filled,
              expected.exit_order_read_failures))
        return bool(await cursor.fetchone())

    async def set_exit_order(self, position_id: int, order_id: Optional[str],
                             filled: Optional[float], read_failures: int = 0, *,
                             expected: Optional[Position] = None) -> bool:
        """Store (or clear, with None) the exit sell resting for a position."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("BEGIN IMMEDIATE")
            if expected is not None and not await self._matches_exit(db, position_id, expected):
                return False
            cursor = await db.execute(
                "UPDATE positions SET exit_order_id = ?, exit_order_filled = ?, "
                "exit_order_read_failures = ? WHERE id = ?",
                (order_id, filled, read_failures, position_id),
            )
            await db.commit()
            return cursor.rowcount == 1

    async def record_partial_exit(self, position_id: int, trade_log: TradeLog, remaining: float,
                                  *, expected: Optional[Position] = None, **columns) -> bool:
        """Log the sold part of a position and shrink it to what remains, in one transaction.

        ``columns`` (status, exit_order_id, exit_order_filled, exit_order_read_failures)
        are set in the same update.
        """
        if set(columns) - {"status", "exit_order_id", "exit_order_filled",
                           "exit_order_read_failures"}:
            raise ValueError(f"record_partial_exit cannot set {sorted(columns)}")
        trade_dict = asdict(trade_log)
        trade_dict['entry_timestamp'] = trade_log.entry_timestamp.isoformat()
        trade_dict['exit_timestamp'] = trade_log.exit_timestamp.isoformat()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("BEGIN IMMEDIATE")
            if expected is not None and not await self._matches_exit(db, position_id, expected):
                return False
            inserted = await db.execute("""
                INSERT INTO trade_logs (market_id, side, entry_price, exit_price, quantity, pnl, entry_timestamp, exit_timestamp, rationale, strategy)
                VALUES (:market_id, :side, :entry_price, :exit_price, :quantity, :pnl, :entry_timestamp, :exit_timestamp, :rationale, :strategy)
            """, trade_dict)
            if inserted.rowcount != 1:
                return False
            sets = "".join(f", {c} = ?" for c in columns)
            cursor = await db.execute(f"UPDATE positions SET quantity = ?{sets} WHERE id = ?",
                                      (remaining, *columns.values(), position_id))
            if cursor.rowcount != 1:
                return False
            await db.commit()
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
        trade_dict = asdict(trade_log)
        trade_dict['entry_timestamp'] = trade_log.entry_timestamp.isoformat()
        trade_dict['exit_timestamp'] = trade_log.exit_timestamp.isoformat()
        
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                INSERT INTO trade_logs (market_id, side, entry_price, exit_price, quantity, pnl, entry_timestamp, exit_timestamp, rationale, strategy)
                VALUES (:market_id, :side, :entry_price, :exit_price, :quantity, :pnl, :entry_timestamp, :exit_timestamp, :rationale, :strategy)
            """, trade_dict)
            await db.commit()
            self.logger.info(f"Added trade log for market {trade_log.market_id}.")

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
            self.logger.error("Error logging LLM query.")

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
            self.logger.error("Failed to upsert daily cost.")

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
            not isinstance(position, Position)
            or position.live is not False or position.status != "open"
            or any(field is not None for field in (
                position.id, position.exit_order_id,
                position.exit_order_filled, position.exit_order_read_failures,
            ))
            or position.side not in ("YES", "NO")
            or type(position.quantity) is not int or not 0 < position.quantity < 2**63
            or type(position.entry_price) not in (int, float) or not 0 < position.entry_price < 1
        ):
            return False
        market = position.market_id
        if (not isinstance(market, str) or not 1 <= len(market) <= 255
                or not market.isascii() or not market.isprintable() or " " in market):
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

    @staticmethod
    async def _entry_busy(db) -> bool:
        cursor = await db.execute(
            "SELECT 1 FROM entry_receipts WHERE state IN ('pending', 'review') LIMIT 1"
        )
        return bool(await cursor.fetchone())

    @staticmethod
    async def _entry_matches(db, position: Position, status: str) -> bool:
        if owner_managed(position):
            return False
        # Both the pre-dispatch claim and the fill commit must still describe
        # the same owner. SQLite IS compares nullable fields without a wildcard.
        cursor = await db.execute("""
            SELECT 1 FROM positions
            WHERE id = ? AND market_id = ? AND side = ? AND quantity = ?
                AND entry_price = ? AND timestamp = ? AND status = ? AND live = 0
                AND strategy IS ? AND rationale IS ?
                AND exit_order_id IS NULL AND exit_order_filled IS NULL
                AND exit_order_read_failures IS NULL
                AND NOT EXISTS (
                    SELECT 1 FROM positions p WHERE p.market_id = positions.market_id
                      AND p.id != positions.id
                      AND (p.status NOT IN ('closed', 'voided') OR p.exit_order_id IS NOT NULL)
                )
        """, (position.id, position.market_id, position.side, position.quantity,
              position.entry_price, position.timestamp.isoformat(), status,
              position.strategy, position.rationale))
        return bool(await cursor.fetchone())

    async def void_stale_entry(self, position: Position) -> bool:
        """Retire only the same unclaimed reservation that the caller checked."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("BEGIN IMMEDIATE")
            if not await self._entry_matches(db, position, "open"):
                return False
            cursor = await db.execute("""
                UPDATE positions SET status = 'voided'
                WHERE id = ? AND NOT EXISTS (
                    SELECT 1 FROM entry_receipts WHERE position_id = positions.id
                )
            """, (position.id,))
            await db.commit()
            return cursor.rowcount == 1

    async def begin_entry(self, position: Position, request_id: str, limit_cents: int) -> bool:
        """Persist the terms before dispatch. No second buy while a request is unresolved."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("BEGIN IMMEDIATE")
            if await self._entry_busy(db) or not await self._entry_matches(db, position, "open"):
                return False
            cursor = await db.execute("""
                INSERT OR IGNORE INTO entry_receipts
                    (position_id, client_order_id, market_id, side, requested_count, limit_cents, state)
                VALUES (?, ?, ?, ?, ?, ?, 'pending')
            """, (position.id, request_id, position.market_id, position.side,
                  position.quantity, limit_cents))
            if cursor.rowcount != 1:
                return False
            await db.execute("UPDATE positions SET status = 'pending' WHERE id = ?", (position.id,))
            await db.commit()
            return True

    async def finish_entry(
        self, position: Position, request_id: str, limit_cents: int, reply: object
    ) -> EntryReceipt | None:
        """Commit the receipt and the inventory change together, or leave the claim intact."""
        receipt = entry_receipt(
            reply, client_order_id=request_id, side=position.side,
            requested=position.quantity, limit_cents=limit_cents,
        )
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("BEGIN IMMEDIATE")
            if not await self._entry_matches(db, position, "pending"):
                return None
            cursor = await db.execute("""
                UPDATE entry_receipts SET state = ?, order_id = ?, fill_count = ?,
                    average_price = ?, average_fee = ?, updated_at = CURRENT_TIMESTAMP
                WHERE position_id = ? AND client_order_id = ? AND market_id = ?
                    AND side = ? AND requested_count = ? AND limit_cents = ?
                    AND state = 'pending' AND order_id IS NULL AND fill_count IS NULL
            """, (receipt.state, receipt.order_id, receipt.filled, receipt.price, receipt.fee,
                  position.id, request_id, position.market_id, position.side,
                  position.quantity, limit_cents))
            if cursor.rowcount != 1:
                return None
            if receipt.state in ("filled", "partial"):
                await db.execute("""
                    UPDATE positions SET status = 'open', live = 1, quantity = ?, entry_price = ?
                    WHERE id = ?
                """, (receipt.filled, receipt.price, position.id))
            elif receipt.state == "unfilled":
                await db.execute("UPDATE positions SET status = 'voided' WHERE id = ?", (position.id,))
                await db.execute("UPDATE markets SET has_position = 0 WHERE market_id = ?",
                                 (position.market_id,))
            await db.commit()
            return receipt

    async def reject_entry(self, position: Position, request_id: str, limit_cents: int) -> bool:
        """Release a pending claim whose order was definitely refused, or change nothing."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("BEGIN IMMEDIATE")
            if not await self._entry_matches(db, position, "pending"):
                return False
            cursor = await db.execute("""
                UPDATE entry_receipts SET state = 'rejected', updated_at = CURRENT_TIMESTAMP
                WHERE position_id = ? AND client_order_id = ? AND market_id = ?
                    AND side = ? AND requested_count = ? AND limit_cents = ?
                    AND state = 'pending' AND order_id IS NULL AND fill_count IS NULL
            """, (position.id, request_id, position.market_id, position.side,
                  position.quantity, limit_cents))
            if cursor.rowcount != 1:
                return False
            await db.execute("UPDATE positions SET status = 'voided' WHERE id = ?", (position.id,))
            await db.execute("UPDATE markets SET has_position = 0 WHERE market_id = ?",
                             (position.market_id,))
            await db.commit()
            return True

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
                WHERE id = ? AND status = 'open' AND live = 0
                  AND NOT EXISTS (SELECT 1 FROM entry_receipts WHERE position_id = positions.id)
            """, (entry_price, position_id))
            await db.commit()
        self.logger.info(f"Updated position {position_id} to live.")

    async def add_position(self, position: Position, *, reserve_market: bool = False) -> Optional[int]:
        """
        Adds a new position to the database, if one doesn't already exist for the same market and side.
        
        Args:
            position: The position to add.
        
        Returns:
            The ID of the newly inserted position, or None if a position already exists.
        """
        async with aiosqlite.connect(self.db_path) as db:
            # Reserve both sides for an automated buy. A concurrent writer must
            # never replace an active, pending or unreconciled row.
            await db.execute("BEGIN IMMEDIATE")
            if reserve_market and await self._entry_busy(db):
                return None
            existing = await db.execute("""
                SELECT 1 FROM positions WHERE market_id = ? AND (? OR side = ?)
                  AND (status NOT IN ('closed', 'voided') OR exit_order_id IS NOT NULL)
            """, (position.market_id, reserve_market, position.side))
            if await existing.fetchone():
                return None
            position_dict = asdict(position)
            # aiosqlite does not support dataclasses with datetime objects
            position_dict['timestamp'] = position.timestamp.isoformat()

            cursor = await db.execute("""
                INSERT OR REPLACE INTO positions (market_id, side, entry_price, quantity, timestamp, rationale, confidence, live, status, strategy, stop_loss_price, take_profit_price, max_hold_hours, target_confidence_change)
                VALUES (:market_id, :side, :entry_price, :quantity, :timestamp, :rationale, :confidence, :live, :status, :strategy, :stop_loss_price, :take_profit_price, :max_hold_hours, :target_confidence_change)
            """, position_dict)
            # Set has_position in the same transaction as the reservation.
            await db.execute("UPDATE markets SET has_position = 1 WHERE market_id = ?", (position.market_id,))
            await db.commit()

            self.logger.info(f"Added position for market {position.market_id}", position_id=cursor.lastrowid)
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
