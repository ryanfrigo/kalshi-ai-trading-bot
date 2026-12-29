#!/usr/bin/env python3
"""
Example strategy runner: the LLM-driven directional loop behind ``cli.py run``.

It wires the toolbox pieces into one long-running process: market ingestion,
trading cycles, position tracking and evaluation. Each decision is one LLM
call through ``kalshi_toolbox/clients/xai_client.py`` -> ``openrouter_client.py``
(an OpenRouter fallback chain: try the configured model, fall back if it
errors). Configure the model and fallback order in
``kalshi_toolbox/config/settings.py``.

This is one example of how to assemble the parts. Fork it to build your own.

    python cli.py run                     # paper mode (default)
    python cli.py run --live              # real orders
    python cli.py run --safe-compounder   # math-only example strategy
"""

import asyncio
import argparse
import time
import signal
from datetime import datetime, timedelta
from typing import Optional

from kalshi_toolbox.jobs.trade import run_trading_job
from kalshi_toolbox.jobs.ingest import run_ingestion
from kalshi_toolbox.jobs.track import run_tracking
from kalshi_toolbox.jobs.evaluate import run_evaluation
from kalshi_toolbox.utils.logging_setup import setup_logging, get_trading_logger
from kalshi_toolbox.utils.database import DatabaseManager
from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.clients.xai_client import XAIClient
from kalshi_toolbox.config.settings import settings

from kalshi_toolbox.strategies.unified_trading_system import run_unified_trading_system, TradingSystemConfig


class TradingBot:
    """Long-running example bot: ingestion, trading cycles, tracking, evaluation.

    Runs the unified example strategy (LLM directional trades) on a fixed
    cycle. Market making is disabled and places no quotes. Paper mode unless ``live_mode`` is True; the risk
    governor in the Kalshi client still gates every live order.
    """

    def __init__(self, live_mode: bool = False):
        self.live_mode = live_mode
        self.logger = get_trading_logger("trading_bot")
        self.shutdown_event = asyncio.Event()
        
        # Set live trading in settings
        settings.trading.live_trading_enabled = live_mode
        settings.trading.paper_trading_mode = not live_mode
        
        # Add detailed logging for debugging
        self.logger.info(
            f"Trading bot initialized - "
            f"Mode: {'LIVE TRADING' if live_mode else 'PAPER TRADING'}"
        )
        self.logger.info(f"📊 CLI live_mode parameter: {live_mode}")
        self.logger.info(f"⚙️ settings.trading.live_trading_enabled: {settings.trading.live_trading_enabled}")
        self.logger.info(f"⚙️ settings.trading.paper_trading_mode: {settings.trading.paper_trading_mode}")
        
        if live_mode:
            self.logger.warning("⚠️ LIVE TRADING MODE ENABLED - REAL MONEY WILL BE USED")
            self.logger.warning("⚠️ All orders will be placed on the Kalshi exchange")
        else:
            self.logger.info("📝 Paper trading mode - orders will be simulated")

    async def run_trading_mode(self):
        """Run the example trading system with all its strategies."""
        try:
            self.logger.info("Trading bot started")
            self.logger.info(f"📊 Trading Mode: {'LIVE' if self.live_mode else 'PAPER'}")
            self.logger.info(f"💰 Daily AI Budget: ${settings.trading.daily_ai_budget}")
            self.logger.info("⚡ Features: Portfolio Optimization + Dynamic Exits")
            self.logger.info("Market making is disabled and places no quotes.")
            
            # 🚨 CRITICAL FIX: Initialize database FIRST and wait for completion
            self.logger.info("🔧 Initializing database...")
            db_manager = DatabaseManager()
            await self._ensure_database_ready(db_manager)
            self.logger.info("✅ Database initialization complete!")
            
            # Initialize other components
            kalshi_client = KalshiClient()

            # LLM client — single-model with OpenRouter fallback chain. The
            # XAIClient name is historical; it routes through OpenRouter,
            # not xAI directly. Cost tracking lives on this client.
            self.xai_client = XAIClient(db_manager=db_manager)

            # Small delay to ensure everything is ready
            await asyncio.sleep(1)
            
            # Start market ingestion first
            self.logger.info("🔄 Starting market ingestion...")
            # Run initial ingestion synchronously so trading cycles have data
            self.logger.info("📥 Running initial market ingestion (this may take 1-2 minutes)...")
            market_queue = asyncio.Queue()
            await run_ingestion(db_manager, market_queue)
            self.logger.info("✅ Initial market ingestion complete. Starting trading cycles.")
            
            # Then start background refresh loop
            ingestion_task = asyncio.create_task(self._run_market_ingestion(db_manager, kalshi_client))
            
            # Run remaining background tasks
            self.logger.info("Starting trading and monitoring tasks...")
            tasks = [
                ingestion_task,  # Already started
                asyncio.create_task(self._run_trading_cycles(db_manager, kalshi_client)),
                asyncio.create_task(self._run_position_tracking(db_manager, kalshi_client)),
                asyncio.create_task(self._run_performance_evaluation(db_manager))
            ]
            
            # Setup shutdown handler. Log which signal arrived so unexpected
            # shutdowns (issue #37) can be diagnosed. SIGINT = Ctrl-C from the
            # user. SIGTERM is almost always external: parent shell closing,
            # systemd / launchd / cloud platform stopping the process, an
            # OOM-killer first warning, or `kill <pid>` from another shell.
            # SIGHUP fires when the controlling terminal disappears (closed
            # SSH session without nohup/tmux/screen).
            def signal_handler(signum: int):
                try:
                    sig_name = signal.Signals(signum).name
                except ValueError:
                    sig_name = str(signum)
                self.logger.info(f"🛑 Shutdown signal received: {sig_name} ({signum})")
                if sig_name == "SIGTERM":
                    self.logger.info(
                        "    SIGTERM came from outside the bot — common sources: "
                        "parent shell closing, systemd/launchd timeout, cloud "
                        "platform auto-stop, or `kill <pid>` from another shell. "
                        "If this is unexpected, run inside tmux/screen or with nohup."
                    )
                self.shutdown_event.set()
                for task in tasks:
                    task.cancel()

            # Handle Ctrl+C and external termination gracefully.
            # SIGHUP is POSIX-only — skip on Windows where it doesn't exist.
            sig_names = ["SIGINT", "SIGTERM", "SIGHUP"]
            for name in sig_names:
                sig = getattr(signal, name, None)
                if sig is None:
                    continue
                signal.signal(sig, lambda s, f, _sig=sig: signal_handler(_sig))
            
            # Wait for shutdown or completion
            await asyncio.gather(*tasks, return_exceptions=True)

            await self.xai_client.close()
            await kalshi_client.close()
            
            self.logger.info("Trading bot shut down gracefully")
            
        except Exception as e:
            self.logger.error(f"Error in trading bot: {e}")
            raise

    async def _ensure_database_ready(self, db_manager: DatabaseManager):
        """Ensure database is fully initialized before starting any tasks."""
        try:
            # Initialize the database first to create all tables
            await db_manager.initialize()
            
            # Verify tables exist by checking one of them
            import aiosqlite
            async with aiosqlite.connect(db_manager.db_path) as db:
                await db.execute("SELECT COUNT(*) FROM positions LIMIT 1")
                await db.execute("SELECT COUNT(*) FROM markets LIMIT 1") 
                await db.execute("SELECT COUNT(*) FROM trade_logs LIMIT 1")
            
            self.logger.info("🎯 Database tables verified and ready")
        except Exception as e:
            self.logger.error(f"Database initialization failed: {e}")
            raise

    async def _run_market_ingestion(self, db_manager: DatabaseManager, kalshi_client: KalshiClient):
        """Background task for market data ingestion."""
        while not self.shutdown_event.is_set():
            try:
                # Create a queue for market ingestion (not consumed by the trading cycles)
                market_queue = asyncio.Queue()
                # ✅ FIXED: Pass the shared database manager
                await run_ingestion(db_manager, market_queue)
                await asyncio.sleep(300)  # Run every 5 minutes (much slower to prevent 429s)
            except Exception as e:
                self.logger.error(f"Error in market ingestion: {e}")
                await asyncio.sleep(60)

    async def _run_trading_cycles(self, db_manager: DatabaseManager, kalshi_client: KalshiClient):
        """Main trading cycles."""
        cycle_count = 0
        
        while not self.shutdown_event.is_set():
            try:
                # Check daily AI cost limits before starting cycle
                if not await self._check_daily_ai_limits():
                    if self.xai_client.daily_tracker.unavailable:
                        # Another process may have a request in flight: try again next cycle
                        await asyncio.sleep(settings.trading.scan_interval_seconds)
                    else:
                        # Sleep until next day if limits reached
                        await self._sleep_until_next_day()
                    continue
                
                cycle_count += 1
                self.logger.info(f"🔄 Starting trading cycle #{cycle_count}")
                
                # Run the unified trading system
                results = await run_trading_job()
                
                if results is None:
                    self.logger.warning(f"Cycle #{cycle_count} stopped without a report")
                else:
                    self.logger.info(f"Cycle #{cycle_count} finished")

                # Wait for next cycle (settings.trading.scan_interval_seconds)
                await asyncio.sleep(settings.trading.scan_interval_seconds)
                
            except Exception as e:
                self.logger.error(f"Error in trading cycle #{cycle_count}: {e}")
                await asyncio.sleep(60)

    async def _check_daily_ai_limits(self) -> bool:
        """
        Check if we should continue trading based on daily AI cost limits.
        Returns True if we can continue, False if we should pause.
        """
        if not settings.trading.enable_daily_cost_limiting:
            return True

        # Each cycle spends through its own client, so reload the saved ledger here.
        if hasattr(self, "xai_client") and self.xai_client is not None:
            # Load first: the check refuses all day once the figures in memory are unavailable.
            self.xai_client.daily_tracker = self.xai_client._load_daily_tracker()
            if not await self.xai_client._check_daily_limits():
                tracker = self.xai_client.daily_tracker
                if tracker.unavailable:
                    self.logger.warning("AI usage file unavailable or in use - trading paused for one cycle")
                    return False
                self.logger.warning(
                    "🚫 Daily AI cost limit reached - trading paused",
                    daily_cost=tracker.total_cost,
                    daily_limit=tracker.daily_limit,
                    requests_today=tracker.request_count,
                )
                return False

        return True

    async def _sleep_until_next_day(self):
        """Sleep until the next day (midnight) when daily limits reset."""
        if not settings.trading.sleep_when_limit_reached:
            # Just sleep for a normal cycle if sleep is disabled
            await asyncio.sleep(60)
            return
        
        # Calculate time until next day
        now = datetime.now()
        next_day = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        seconds_until_next_day = (next_day - now).total_seconds()
        
        # Ensure we don't sleep for more than 24 hours (safety check)
        max_sleep = 24 * 60 * 60  # 24 hours
        sleep_time = min(seconds_until_next_day, max_sleep)
        
        if sleep_time > 0:
            hours_to_sleep = sleep_time / 3600
            self.logger.info(
                f"💤 Sleeping until next day to reset AI limits - {hours_to_sleep:.1f} hours"
            )
            
            # Sleep in chunks to allow for graceful shutdown
            chunk_size = 300  # 5 minutes per chunk
            while sleep_time > 0 and not self.shutdown_event.is_set():
                current_chunk = min(chunk_size, sleep_time)
                await asyncio.sleep(current_chunk)
                sleep_time -= current_chunk
            
            self.logger.info("🌅 Daily AI limits reset - resuming trading")
        else:
            # Safety fallback
            await asyncio.sleep(60)

    async def _run_position_tracking(self, db_manager: DatabaseManager, kalshi_client: KalshiClient):
        """Background task for position tracking and exit strategies."""
        while not self.shutdown_event.is_set():
            try:
                # ✅ FIXED: Pass the shared database manager
                await run_tracking(db_manager, live=self.live_mode)
                await asyncio.sleep(120)  # Check positions every 2 minutes (slower to reduce API load)
            except Exception as e:
                self.logger.error(f"Error in position tracking: {e}")
                await asyncio.sleep(30)

    async def _run_performance_evaluation(self, db_manager: DatabaseManager):
        """Background task for performance evaluation."""
        while not self.shutdown_event.is_set():
            try:
                await run_evaluation()
                await asyncio.sleep(300)  # Run every 5 minutes
            except Exception as e:
                self.logger.error(f"Error in performance evaluation: {e}")
                await asyncio.sleep(300)

    async def run(self):
        """Run the bot until it is stopped."""
        await self.run_trading_mode()
