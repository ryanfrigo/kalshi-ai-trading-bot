"""Strategy settings on settings.trading reach the job, and market making ships disabled."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from kalshi_toolbox.config import settings as cfg
from kalshi_toolbox.config.settings import TradingConfig, settings
from kalshi_toolbox.jobs.trade import _config
from kalshi_toolbox.strategies.portfolio.optimizer import AdvancedPortfolioOptimizer
from kalshi_toolbox.strategies.unified_trading_system import TradingSystemConfig, UnifiedAdvancedTradingSystem
from tests.test_strategies_unified_immediate import run


@pytest.mark.parametrize("name, read", [
    ("market_making_allocation", lambda: _config().market_making_allocation),
    ("directional_allocation", lambda: _config().directional_trading_allocation),
    ("arbitrage_allocation", lambda: _config().arbitrage_allocation),
    ("max_volatility", lambda: _config().max_portfolio_volatility),
    ("max_correlation", lambda: _config().max_correlation_exposure),
    ("min_position_size", lambda: _optimizer().min_position_size),
    ("max_volatility", lambda: _optimizer().max_portfolio_volatility),
    ("max_correlation", lambda: _optimizer().max_correlation),
])
def test_a_changed_setting_is_used(monkeypatch, name, read):
    assert not hasattr(cfg, name), "a module-level copy has no effect"
    monkeypatch.setattr(settings.trading, name, 0.07)
    assert read() == 0.07


def _optimizer():
    return AdvancedPortfolioOptimizer(MagicMock(), MagicMock(), MagicMock())


def test_defaults_keep_the_other_strategies_unchanged():
    config = TradingConfig()
    assert (config.directional_allocation, config.arbitrage_allocation) == (0.50, 0.10)
    assert (config.min_position_size, config.max_volatility, config.max_correlation) == (5.0, 0.20, 0.70)
    assert TradingSystemConfig().directional_trading_allocation == 0.70


def test_market_making_is_disabled_by_default():
    assert TradingConfig().enable_market_making is False
    assert TradingConfig().market_making_allocation == 0
    assert _config().market_making_allocation == TradingSystemConfig().market_making_allocation == 0


@pytest.mark.parametrize("enabled, calls", [(False, 0), (True, 1)])
def test_the_switch_stops_market_making_even_with_capital(monkeypatch, enabled, calls):
    monkeypatch.setattr(settings.trading, "enable_market_making", enabled, raising=False)
    system = UnifiedAdvancedTradingSystem(MagicMock(), MagicMock(), MagicMock())
    system.market_making_capital = 500.0
    system.market_maker = MagicMock(analyze_market_making_opportunities=AsyncMock(return_value=[]))
    assert run(system._execute_market_making_strategy(["m"]))["orders_placed"] == 0
    assert system.market_maker.analyze_market_making_opportunities.await_count == calls


def test_drawdown_limit_comes_from_the_value_the_governor_reads(monkeypatch):
    from kalshi_toolbox.risk.risk_governor import configured_limits

    monkeypatch.setattr(cfg, "max_drawdown", 0.05)
    assert _config().max_drawdown_limit == 0.05
    assert configured_limits()[1] == 5.0
