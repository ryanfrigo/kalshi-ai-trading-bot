"""The trading loop sleeps settings.trading.scan_interval_seconds between cycles (#104)."""

import asyncio
import logging

import beast_mode_bot
from src.config.settings import settings


def test_one_cycle_sleeps_the_configured_scan_interval(monkeypatch):
    monkeypatch.setattr(settings.trading, "scan_interval_seconds", 7)

    # Skip __init__: it rewrites the global live/paper flags.
    bot = object.__new__(beast_mode_bot.BeastModeBot)
    bot.logger = logging.getLogger("test_trading_cycle_interval")
    bot.shutdown_event = asyncio.Event()

    async def limits_ok():
        return True

    async def no_results():
        return None

    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        bot.shutdown_event.set()

    monkeypatch.setattr(bot, "_check_daily_ai_limits", limits_ok)
    monkeypatch.setattr(beast_mode_bot, "run_trading_job", no_results)
    monkeypatch.setattr(beast_mode_bot.asyncio, "sleep", fake_sleep)

    asyncio.run(bot._run_trading_cycles(db_manager=None, kalshi_client=None))

    # A bad attribute path lands in the except branch, which sleeps a hard-coded 60.
    assert sleeps == [7]
