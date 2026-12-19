"""The trading cycle must hand its DB to XAIClient and close all clients."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kalshi_toolbox.jobs import trade


@pytest.mark.asyncio
async def test_cycle_passes_db_manager_to_xai_client():
    db, exchange, ai = (MagicMock(close=AsyncMock()) for _ in range(3))
    results = trade.TradingSystemResults()
    with patch.object(trade, "DatabaseManager", return_value=db), patch.object(
        trade, "KalshiClient", return_value=exchange
    ), patch.object(
        trade, "run_unified_trading_system", AsyncMock(return_value=results)
    ), patch.object(
        trade, "XAIClient", return_value=ai
    ) as xai:
        assert await trade.run_trading_job() is results
    xai.assert_called_once_with(db_manager=db)
    for service in (db, exchange, ai):
        service.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_client_setup_failure_cleans_up_without_restarting():
    db, exchange = (MagicMock(close=AsyncMock()) for _ in range(2))
    with patch.object(trade, "DatabaseManager", return_value=db), patch.object(
        trade, "KalshiClient", return_value=exchange
    ), patch.object(trade, "run_unified_trading_system", AsyncMock()) as start, patch.object(
        trade, "XAIClient", side_effect=RuntimeError
    ) as provider:
        assert await trade.run_trading_job() is None
    provider.assert_called_once_with(db_manager=db)
    start.assert_not_called()
    db.close.assert_awaited_once()
    exchange.close.assert_awaited_once()
