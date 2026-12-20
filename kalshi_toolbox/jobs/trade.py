"""Run a single portfolio cycle with one database and a fixed trading mode."""

from contextlib import AsyncExitStack
from typing import Optional

from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.clients.xai_client import XAIClient
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.config.trading_mode import entry_mode, trading_scope
from kalshi_toolbox.strategies.unified_trading_system import (
    TradingSystemConfig,
    TradingSystemResults,
    run_unified_trading_system,
)
from kalshi_toolbox.utils.database import DatabaseManager
from kalshi_toolbox.utils.logging_setup import get_trading_logger


def _config() -> TradingSystemConfig:
    return TradingSystemConfig(
        # Capital allocation (can be adjusted based on market conditions)
        market_making_allocation=getattr(settings.trading, 'market_making_allocation', 0.40),
        directional_trading_allocation=getattr(settings.trading, 'directional_allocation', 0.50),
        arbitrage_allocation=getattr(settings.trading, 'arbitrage_allocation', 0.10),

        # Risk management
        max_portfolio_volatility=getattr(settings.trading, 'max_volatility', 0.20),
        max_correlation_exposure=getattr(settings.trading, 'max_correlation', 0.70),
        max_single_position=getattr(settings.trading, 'max_single_position', 0.15),

        # Performance targets
        target_sharpe_ratio=getattr(settings.trading, 'target_sharpe', 2.0),
        target_annual_return=getattr(settings.trading, 'target_return', 0.30),
        max_drawdown_limit=getattr(settings.trading, 'max_drawdown', 0.15),

        # Rebalancing
        rebalance_frequency_hours=getattr(settings.trading, 'rebalance_hours', 6),
        profit_taking_threshold=getattr(settings.trading, 'profit_threshold', 0.25),
        loss_cutting_threshold=getattr(settings.trading, 'loss_threshold', 0.10)
    )


async def run_trading_job() -> Optional[TradingSystemResults]:
    """Run once. An interrupted strategy may already have sent a request."""
    logger = get_trading_logger("trading_job")
    mode = entry_mode()
    if mode is None:
        logger.error("Inconsistent trading mode. Job skipped.")
        return None

    async def release(resource):
        try:
            await resource.close()
        except Exception:
            logger.warning("Client cleanup failed. Check resources before restarting.")

    try:
        with trading_scope(mode):
            async with AsyncExitStack() as resources:
                db = DatabaseManager()
                resources.push_async_callback(release, db)
                await db.initialize()
                if entry_mode() is not mode:
                    logger.warning("Trading mode changed during initialization. Job stopped.")
                    return None
                exchange = KalshiClient()
                resources.push_async_callback(release, exchange)
                ai = XAIClient(db_manager=db)
                resources.push_async_callback(release, ai)
                return await run_unified_trading_system(db, exchange, ai, _config())
    except Exception:
        logger.error("Trading job stopped. Check requests and fills before retrying.")
        return None


async def run_legacy_trading() -> Optional[TradingSystemResults]:
    """Compatibility entry point for callers of the original job."""
    return await run_trading_job()
