"""A failed cycle may have reached the exchange. Do not run a second strategy."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from kalshi_toolbox.config.trading_mode import entry_mode
from kalshi_toolbox.jobs import trade


@pytest.fixture
def job(monkeypatch):
    monkeypatch.setattr(trade.settings.trading, "live_trading_enabled", False)
    monkeypatch.setattr(trade.settings.trading, "paper_trading_mode", True)
    db = MagicMock(initialize=AsyncMock(), close=AsyncMock(), get_eligible_markets=AsyncMock(return_value=[]))
    exchange = MagicMock(close=AsyncMock())
    ai = MagicMock(close=AsyncMock())
    logger = MagicMock()
    run = AsyncMock(return_value=trade.TradingSystemResults())
    monkeypatch.setattr(trade, "get_trading_logger", MagicMock(return_value=logger))
    monkeypatch.setattr(trade, "DatabaseManager", MagicMock(return_value=db))
    monkeypatch.setattr(trade, "KalshiClient", MagicMock(return_value=exchange))
    monkeypatch.setattr(trade, "XAIClient", MagicMock(return_value=ai))
    monkeypatch.setattr(trade, "run_unified_trading_system", run)
    return SimpleNamespace(db=db, exchange=exchange, ai=ai, run=run, logger=logger)


def check_once(job):
    trade.DatabaseManager.assert_called_once_with()
    trade.KalshiClient.assert_called_once_with()
    trade.XAIClient.assert_called_once_with(db_manager=job.db)
    job.db.initialize.assert_awaited_once_with()
    for resource in (job.ai, job.exchange, job.db):
        resource.close.assert_awaited_once_with()
    job.run.assert_awaited_once()
    assert job.run.await_args.args[:3] == (job.db, job.exchange, job.ai)
    job.db.get_eligible_markets.assert_not_awaited()
    assert "fixture-detail" not in str(job.logger.mock_calls)


@pytest.mark.parametrize("entry", ["run_trading_job", "run_legacy_trading"])
async def test_one_cycle_shares_the_initialized_budget_mirror(job, entry):
    assert await getattr(trade, entry)() is job.run.return_value
    check_once(job)


async def test_a_failed_cycle_does_not_start_a_second_strategy(job):
    job.run.side_effect = RuntimeError("fixture-detail")
    result = await trade.run_trading_job()
    check_once(job)
    assert result is None


async def test_cancellation_propagates_after_releasing_clients(job):
    job.run.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await trade.run_trading_job()
    check_once(job)


async def test_cleanup_failure_does_not_hide_activity_or_skip_other_resources(job):
    job.ai.close.side_effect = RuntimeError("fixture-detail")
    assert await trade.run_trading_job() is job.run.return_value
    check_once(job)


async def test_database_failure_precedes_constructing_network_clients(job):
    job.db.initialize.side_effect = RuntimeError("fixture-detail")
    assert await trade.run_trading_job() is None
    job.db.close.assert_awaited_once()
    trade.KalshiClient.assert_not_called()
    trade.XAIClient.assert_not_called()
    job.run.assert_not_awaited()


async def test_constructor_failure_releases_the_first_client(job):
    trade.XAIClient.side_effect = RuntimeError("fixture-detail")
    assert await trade.run_trading_job() is None
    trade.KalshiClient.assert_called_once()
    trade.XAIClient.assert_called_once()
    job.exchange.close.assert_awaited_once()
    job.db.close.assert_awaited_once()
    job.run.assert_not_awaited()


async def test_mode_cannot_escalate_during_initialization(job, monkeypatch):
    async def change_mode():
        monkeypatch.setattr(trade.settings.trading, "live_trading_enabled", True)
        monkeypatch.setattr(trade.settings.trading, "paper_trading_mode", False)
        assert entry_mode() is None

    job.db.initialize.side_effect = change_mode
    assert await trade.run_trading_job() is None
    job.db.close.assert_awaited_once()
    trade.KalshiClient.assert_not_called()
    job.run.assert_not_awaited()


async def test_inconsistent_mode_stops_before_initializing(job, monkeypatch):
    monkeypatch.setattr(trade.settings.trading, "live_trading_enabled", True)
    assert await trade.run_trading_job() is None
    trade.DatabaseManager.assert_not_called()
    job.run.assert_not_awaited()
