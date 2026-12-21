"""The compounder's preview setting cannot silently arm another scan."""
import asyncio

import pytest

from kalshi_toolbox.strategies.safe_compounder import SafeCompounder
from tests.test_compounder_live_path import FakeClient, _opp


class OneMarket(SafeCompounder):
    async def _fetch_all_markets(self):
        return []

    async def _check_orderbook_and_price(self, candidates):
        return [dict(_opp(), volume=120)] * 2


@pytest.fixture(autouse=True)
def no_pause(monkeypatch):
    async def instant(seconds):
        pass

    monkeypatch.setattr(asyncio, "sleep", instant)


@pytest.mark.parametrize("bad", [0, 1, 0.0, "", "false", [], {}, object()])
def test_only_boolean_modes_are_valid(bad):
    client = FakeClient()
    with pytest.raises(ValueError, match="dry_run"):
        OneMarket(client, dry_run=bad)
    bot = OneMarket(client)
    with pytest.raises(ValueError, match="dry_run"):
        asyncio.run(bot.run(dry_run=bad))
    bot.dry_run = bad
    with pytest.raises(ValueError, match="dry_run"):
        asyncio.run(bot.run())
    with pytest.raises(ValueError, match="dry_run"):
        asyncio.run(bot._place_resting_orders([_opp()], 100_000, 100_000))
    assert client.calls == client.placed == []


def test_null_constructor_mode_cannot_send_orders():
    with pytest.raises(ValueError, match="dry_run"):
        OneMarket(FakeClient(), dry_run=None)


def test_explicit_submission_on_a_preview_instance_cannot_arm_the_next_cycle():
    client = FakeClient()
    bot = OneMarket(client)
    first = asyncio.run(bot.run(dry_run=False))
    second = asyncio.run(bot.run())
    assert first["dry_run"] is False and second["dry_run"] is bot.dry_run is True
    assert len(client.placed) == 1
    assert second["placed"] == second["skipped_existing"] == 1


def test_preview_override_of_a_configured_client_stays_in_preview():
    client = FakeClient()
    bot = OneMarket(client, dry_run=False)
    assert asyncio.run(bot.run(dry_run=True))["dry_run"] is True
    assert asyncio.run(bot.run())["dry_run"] is True
    assert not client.placed


def test_a_caller_cannot_upgrade_a_preview_during_a_lookup():
    client = FakeClient()
    bot = OneMarket(client)
    original = client.get_positions

    async def mutate(**kwargs):
        bot.dry_run = False
        return await original(**kwargs)

    client.get_positions = mutate
    result = asyncio.run(bot.run())
    assert result["dry_run"] is True and bot.dry_run is True
    assert not client.placed


def test_switching_a_configured_client_to_preview_during_a_lookup_blocks_dispatch():
    client = FakeClient()
    bot = OneMarket(client, dry_run=False)
    original = client.get_orders

    async def disable(**kwargs):
        bot.dry_run = True
        return await original(**kwargs)

    client.get_orders = disable
    report = asyncio.run(bot.run())
    assert not client.placed and report["errors"] and bot.dry_run is True


def test_a_failed_scan_leaves_the_instance_available_for_preview():
    client = FakeClient()
    bot = OneMarket(client)
    original = client.get_balance

    async def fail():
        raise RuntimeError("balance unavailable")

    client.get_balance = fail
    with pytest.raises(RuntimeError, match="balance"):
        asyncio.run(bot.run(dry_run=False))
    client.get_balance = original
    assert asyncio.run(bot.run())["dry_run"] is True
    assert not client.placed


def test_runtime_cannot_change_during_discovery(monkeypatch, tmp_path):
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path))
    client = FakeClient()
    bot = OneMarket(client)
    original = client.get_balance

    async def move():
        monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path / "new"))
        return await original()

    client.get_balance = move
    result = asyncio.run(bot.run(dry_run=False))
    assert not client.placed and result["errors"]


def test_simultaneous_cycle_cannot_change_an_in_progress_preview():
    async def exercise():
        started = asyncio.Event()
        client = FakeClient()
        bot = OneMarket(client)
        original = client.get_balance

        async def wait():
            started.set()
            await asyncio.Event().wait()

        client.get_balance = wait
        preview = asyncio.create_task(bot.run())
        await started.wait()
        client.get_balance = original
        try:
            with pytest.raises(RuntimeError, match="progress"):
                await bot.run(dry_run=False)
        finally:
            preview.cancel()
            with pytest.raises(asyncio.CancelledError):
                await preview
        assert (await bot.run())["dry_run"] is True
        assert not client.placed

    asyncio.run(asyncio.wait_for(exercise(), timeout=3))
