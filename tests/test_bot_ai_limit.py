"""The bot's daily AI pause follows the saved ledger, not the figures read at startup."""

import asyncio
import pickle
from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pytest

from kalshi_toolbox import bot as bot_module
from kalshi_toolbox.clients.llm_types import DailyUsageTracker
from kalshi_toolbox.clients.xai_client import XAIClient
from kalshi_toolbox.config.settings import settings

TODAY = datetime.now().strftime("%Y-%m-%d")
YESTERDAY = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")


def _save(path, day, cost):
    limit = settings.trading.daily_ai_cost_limit
    with open(path, "wb") as fh:
        pickle.dump(DailyUsageTracker(date=day, total_cost=cost, daily_limit=limit,
                                      is_exhausted=cost >= limit), fh)


@pytest.fixture
def bot(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.trading, "enable_daily_cost_limiting", True)
    # Skip __init__: it rewrites the global live/paper flags.
    bot = object.__new__(bot_module.TradingBot)
    bot.logger = MagicMock()
    bot.xai_client = XAIClient()
    bot.xai_client.usage_file = str(tmp_path / "usage.pkl")
    return bot


def _allowed(bot):
    return asyncio.run(bot._check_daily_ai_limits())


def test_trading_resumes_on_the_day_after_the_limit_was_reached(bot):
    spent = settings.trading.daily_ai_cost_limit
    _save(bot.xai_client.usage_file, TODAY, spent)
    bot.xai_client.daily_tracker = bot.xai_client._load_daily_tracker()
    assert _allowed(bot) is False
    # Midnight passes: both the ledger and the figures in memory are now a day old.
    _save(bot.xai_client.usage_file, YESTERDAY, spent)
    bot.xai_client.daily_tracker.date = YESTERDAY
    assert _allowed(bot) is True


def test_spend_by_another_client_pauses_the_bot(bot):
    assert _allowed(bot) is True
    _save(bot.xai_client.usage_file, TODAY, settings.trading.daily_ai_cost_limit)
    assert _allowed(bot) is False
    fields = bot.logger.warning.call_args.kwargs
    assert fields["daily_cost"] == settings.trading.daily_ai_cost_limit


def test_an_unreadable_ledger_pauses_the_bot(bot):
    with open(bot.xai_client.usage_file, "wb") as fh:
        fh.write(b"\x00not a ledger")
    assert _allowed(bot) is False


def test_a_disabled_limit_never_pauses(bot, monkeypatch):
    monkeypatch.setattr(settings.trading, "enable_daily_cost_limiting", False)
    _save(bot.xai_client.usage_file, TODAY, settings.trading.daily_ai_cost_limit)
    assert _allowed(bot) is True
