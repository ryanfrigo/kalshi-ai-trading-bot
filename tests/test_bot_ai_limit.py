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


def test_a_request_in_flight_elsewhere_pauses_one_cycle_only(bot, monkeypatch):
    """Another process holds a reservation: wait and retry, and do not sleep to midnight."""
    from kalshi_toolbox.clients import budget

    pending = [True]
    monkeypatch.setattr(budget, "has_pending", lambda path: pending[0])
    assert _allowed(bot) is False
    assert "limit reached" not in bot.logger.warning.call_args.args[0]
    pending[0] = False
    assert _allowed(bot) is True


@pytest.mark.parametrize("unavailable,expected", [(True, "cycle"), (False, "midnight")])
def test_only_a_spent_budget_sleeps_until_the_next_day(bot, monkeypatch, unavailable, expected):
    waits = []
    bot.shutdown_event = asyncio.Event()
    bot.xai_client.daily_tracker.unavailable = unavailable

    async def refuse():
        return False

    async def midnight():
        waits.append("midnight")
        bot.shutdown_event.set()

    async def cycle(seconds):
        waits.append("cycle")
        assert seconds == settings.trading.scan_interval_seconds
        bot.shutdown_event.set()

    monkeypatch.setattr(bot, "_check_daily_ai_limits", refuse)
    monkeypatch.setattr(bot, "_sleep_until_next_day", midnight)
    monkeypatch.setattr(bot_module.asyncio, "sleep", cycle)
    asyncio.run(bot._run_trading_cycles(None, None))
    assert waits == [expected]
