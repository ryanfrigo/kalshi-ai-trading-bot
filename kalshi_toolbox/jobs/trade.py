"""
Trading job for the example bot

Runs the unified example trading system:
1. Market making (40% allocation)
2. Directional trading with portfolio optimization (50% allocation)
3. A 10% allocation reserved for arbitrage, which is not implemented
"""

from contextlib import AsyncExitStack
from typing import Optional

from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.clients.xai_client import XAIClient
from kalshi_toolbox.utils.database import DatabaseManager
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.utils.logging_setup import get_trading_logger

# Import the new unified system
from kalshi_toolbox.strategies.unified_trading_system import (
    run_unified_trading_system,
    TradingSystemConfig,
    TradingSystemResults,
)


async def run_trading_job() -> Optional[TradingSystemResults]:
    """Run one configured strategy cycle and release both clients.

    Failure may follow an accepted order. Never enter a second strategy
    or generate fresh proposals as error recovery.
    """
    logger = get_trading_logger("trading_job")
    try:
        # Configure the unified system
        # Use default settings unless overridden
        config = TradingSystemConfig(
            # Capital allocation (can be adjusted based on market conditions)
            market_making_allocation=getattr(settings.trading, "market_making_allocation", 0.40),
            directional_trading_allocation=getattr(
                settings.trading, "directional_allocation", 0.50
            ),
            arbitrage_allocation=getattr(settings.trading, "arbitrage_allocation", 0.10),
            # Risk management
            max_portfolio_volatility=getattr(settings.trading, "max_volatility", 0.20),
            max_correlation_exposure=getattr(settings.trading, "max_correlation", 0.70),
            max_single_position=getattr(settings.trading, "max_single_position", 0.15),
            # Performance targets
            target_sharpe_ratio=getattr(settings.trading, "target_sharpe", 2.0),
            target_annual_return=getattr(settings.trading, "target_return", 0.30),
            max_drawdown_limit=getattr(settings.trading, "max_drawdown", 0.15),
            # Rebalancing
            rebalance_frequency_hours=getattr(settings.trading, "rebalance_hours", 6),
            profit_taking_threshold=getattr(settings.trading, "profit_threshold", 0.25),
            loss_cutting_threshold=getattr(settings.trading, "loss_threshold", 0.10),
        )

        async with AsyncExitStack() as stack:
            db_manager = DatabaseManager()
            stack.push_async_callback(db_manager.close)
            kalshi_client = KalshiClient()
            stack.push_async_callback(kalshi_client.close)
            xai_client = XAIClient(db_manager=db_manager)
            stack.push_async_callback(xai_client.close)
            results = await run_unified_trading_system(
                db_manager, kalshi_client, xai_client, config
            )
            logger.info(
                "Strategy cycle completed. Check receipts for actual fills.",
                planned_positions=results.total_positions,
            )
            return results
    except Exception as exc:
        logger.error(
            "Strategy cycle failed. Check order history before retrying.",
            error_type=type(exc).__name__,
        )
        return None


# For backwards compatibility
async def run_legacy_trading():
    """Legacy entry point - redirects to enhanced system."""
    logger = get_trading_logger("legacy_redirect")
    logger.info("🔄 Legacy trading call redirected to enhanced system")
    return await run_trading_job()
