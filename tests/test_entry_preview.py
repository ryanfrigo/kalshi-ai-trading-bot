"""A paper proposal never becomes inventory or triggers exchange reconciliation."""

import asyncio
from dataclasses import replace
from datetime import datetime

import aiosqlite
import pytest

from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.jobs import execute
from kalshi_toolbox.utils.database import DatabaseManager, Position


@pytest.fixture
async def db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.trading, "live_trading_enabled", False)
    manager = DatabaseManager(str(tmp_path / "local.db"))
    await manager.initialize()
    return manager


def proposal(**kw):
    base = Position("SAMPLE-1", "YES", 0.42, 3, datetime.now(), rationale="fictional-private")
    return replace(base, **kw)


async def entries(db):
    async with aiosqlite.connect(db.db_path) as c:
        return await c.execute_fetchall("SELECT * FROM entry_previews")


class NoExchange:
    def __getattr__(self, name):
        pytest.fail("Paper entry attempted to use the exchange")


async def test_open_row_cannot_be_promoted_by_paper_mode(db):
    candidate = proposal()
    candidate.id = await db.add_position(candidate)
    assert not await execute.execute_position(candidate, False, db, NoExchange())
    assert not await db.get_open_live_positions()
    assert not await entries(db)
    assert len(await db.get_open_non_live_positions()) == 1


async def test_preview_survives_restart_without_creating_position(db):
    candidate = proposal()
    assert await execute.execute_position(candidate, False, db, NoExchange())
    replay = DatabaseManager(db.db_path)
    await replay.initialize()
    assert not await replay.get_markets_with_positions()
    assert not await replay.get_open_positions()
    assert not await replay.get_open_live_positions()
    assert not await replay.get_open_non_live_positions()
    assert not await execute.execute_position(proposal(side="NO"), False, replay, NoExchange())
    rows = await entries(replay)
    assert len(rows) == 1 and rows[0][:4] == ("SAMPLE-1", "YES", 3, "0.42")
    assert "fictional-private" not in str(rows)
    assert candidate.id is None and candidate.live is False


async def test_preview_avoids_both_sides_of_existing_inventory(db):
    original = proposal(side="NO", live=True)
    row_id = await db.add_position(original)
    assert not await execute.execute_position(proposal(), False, db, NoExchange())
    assert not await entries(db)
    assert (await db.get_open_live_positions())[0].id == row_id


async def test_only_one_concurrent_preview_per_ticker(db):
    replies = await asyncio.gather(*(
        execute.execute_position(proposal(), False, db, NoExchange()) for _ in range(5)
    ))
    assert replies.count(True) == len(await entries(db)) == 1


@pytest.mark.parametrize("change", [
    {"live": True}, {"id": 9}, {"side": "bad"}, {"quantity": True}, {"quantity": -1},
    {"entry_price": float("nan")}, {"entry_price": 1}, {"status": "closed"},
    {"exit_order_id": "reserved"}, {"exit_order_read_failures": 0}, {"market_id": " "},
])
async def test_bad_preview_has_no_side_effects(db, change):
    assert not await execute.execute_position(proposal(**change), False, db, NoExchange())
    assert not await entries(db)
    assert not await db.get_open_positions()


@pytest.mark.parametrize("mode", [True, "false", "true", 1, 0, None])
async def test_unavailable_or_mismatched_mode_cannot_reserve_a_row(db, mode):
    assert await execute.process_candidate(proposal(), mode, db, NoExchange()) is None
    assert not await entries(db)
    assert not await db.get_open_positions()


async def test_immediate_and_planned_paper_paths_share_one_preview(db):
    from unittest.mock import AsyncMock, patch

    from kalshi_toolbox.strategies.portfolio.immediate import _evaluate_immediate_trade
    from tests.test_strategies_unified_immediate import (
        FakeKalshi, alloc, legacy_market, make_opp, make_system,
    )

    client = FakeKalshi(legacy_market(40, 60))
    system = make_system(db, client)
    opportunity = make_opp(0.40, 0.60)
    with patch("kalshi_toolbox.utils.position_limits.check_can_add_position",
               AsyncMock(return_value=(True, "ok"))), \
         patch("kalshi_toolbox.utils.cash_reserves.check_can_trade_with_cash_reserves",
               AsyncMock(return_value=(True, "ok"))):
        from kalshi_toolbox.strategies.portfolio.models import DirectionalActivity

        activity = DirectionalActivity()
        await _evaluate_immediate_trade(opportunity, db, client, 1000, entries=activity)
        assert activity.previews == 1 and activity.fills == 0 and activity.committed_cents > 0
        assert len(await entries(db)) == 1
        duplicate = await system._execute_portfolio_allocations(alloc(), [opportunity])
        assert duplicate["paper_previews"] == duplicate["positions_created"] == 0
        new_market = make_opp(0.40, 0.60, market_id="MKT-2")
        result = await system._execute_portfolio_allocations(alloc("MKT-2"), [new_market])
    assert not client.orders
    assert not await db.get_open_positions()
    assert len(await entries(db)) == 2
    assert result["paper_previews"] == 1
    assert result["positions_created"] == result["total_capital_used"] == 0


async def test_partial_fill_cost_is_measured_at_the_receipt_price(db, monkeypatch):
    from unittest.mock import AsyncMock, patch

    from kalshi_toolbox.strategies.portfolio.immediate import _evaluate_immediate_trade
    from kalshi_toolbox.strategies.portfolio.models import DirectionalActivity
    from tests.entry_fakes import enable_fixture_mode, full_reply
    from tests.test_strategies_unified_immediate import (
        FakeKalshi, alloc, legacy_market, make_opp, make_system,
    )

    enable_fixture_mode(monkeypatch)
    client = FakeKalshi(legacy_market(40, 60))
    client.place_order = AsyncMock(side_effect=lambda **kw: {
        **full_reply(**kw), "fill_count": "0.25", "average_fill_price": "0.3900",
    })
    system = make_system(db, client)
    activity = DirectionalActivity()
    with patch("kalshi_toolbox.utils.position_limits.check_can_add_position",
               AsyncMock(return_value=(True, "ok"))), \
         patch("kalshi_toolbox.utils.cash_reserves.check_can_trade_with_cash_reserves",
               AsyncMock(return_value=(True, "ok"))):
        await _evaluate_immediate_trade(make_opp(0.40, 0.60), db, client, 1000, entries=activity)
    summary = system._compile_unified_results({}, alloc(), {}, entries=activity)
    client.place_order.assert_awaited_once()
    assert summary.directional_positions == 1 and summary.directional_previews == 0
    assert summary.total_capital_used == pytest.approx(0.25 * 0.39)
    assert summary.directional_exposure == summary.total_capital_used
    assert summary.expected_annual_return is None
