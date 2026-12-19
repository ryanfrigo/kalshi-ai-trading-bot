"""Offline regression for previews in the legacy directional strategy."""

import asyncio
import sqlite3
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.jobs.execute import (
    execute_position,
    place_profit_taking_orders,
    place_stop_loss_orders,
)
from kalshi_toolbox.jobs.track import run_tracking
from kalshi_toolbox.strategies.portfolio.immediate import _evaluate_immediate_trade
from kalshi_toolbox.utils.database import DatabaseManager, Position
from tests.test_strategies_unified_immediate import (
    FakeKalshi,
    alloc,
    legacy_market,
    make_opp,
    make_system,
)


@pytest_asyncio.fixture
async def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.trading, "live_trading_enabled", False)
    monkeypatch.setattr(settings.trading, "paper_trading_mode", True)
    monkeypatch.setattr(settings.trading, "kelly_fraction", 0.25)
    monkeypatch.setattr(settings.trading, "max_single_position", 0.03)
    db = DatabaseManager(str(tmp_path / "fixture.db"))
    await db.initialize()
    return db


def entry(**kwargs):
    return replace(
        Position("MKT-1", "YES", 0.41, 4, datetime.now(), rationale="sensitive"), **kwargs
    )


def rows(manager, query):
    with sqlite3.connect(manager.db_path) as db:
        return db.execute(query).fetchall()


def no_accounting(manager):
    for table in ("positions", "entry_receipts", "exit_receipts", "exit_fills", "trade_logs"):
        assert not rows(manager, "SELECT * FROM " + table)


@contextmanager
def passing_checks():
    with patch(
        "kalshi_toolbox.utils.position_limits.check_can_add_position",
        AsyncMock(return_value=(True, "ok")),
    ), patch(
        "kalshi_toolbox.utils.cash_reserves.check_can_trade_with_cash_reserves",
        AsyncMock(return_value=(True, "ok")),
    ):
        yield


async def evaluate(manager, client, route):
    with passing_checks():
        offer = make_opp(0.40, 0.60)
        if route == "allocation":
            return await make_system(manager, client)._execute_portfolio_allocations(
                alloc(), [offer]
            )
        await _evaluate_immediate_trade(offer, manager, client, 1000)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["allocation", "immediate"])
async def test_two_routes_one_preview_survives_restart_without_a_position(manager, route):
    client = FakeKalshi(legacy_market(40, 60))
    result = await evaluate(manager, client, route)
    no_accounting(manager)
    first = rows(manager, "SELECT * FROM entry_previews")
    assert len(first) == 1 and "sensitive" not in repr(first)
    assert rows(manager, "SELECT market_id, side FROM entry_previews") == [("MKT-1", "YES")]
    if route == "allocation":
        assert result["previews_recorded"] == 1
        assert result["positions_created"] == result["successful_executions"] == 0
        assert result["total_capital_used"] == 0
    again = DatabaseManager(manager.db_path)
    await again.initialize()
    other = "allocation" if route == "immediate" else "immediate"
    rerun = await evaluate(again, client, other)
    if rerun:
        assert rerun["previews_recorded"] == rerun["failed_executions"] == 0
    assert rows(again, "SELECT * FROM entry_previews") == first
    assert not await again.get_open_live_positions()
    assert not client.orders
    no_accounting(again)


@pytest.mark.asyncio
async def test_concurrent_opposite_previews_can_only_claim_one_market(manager):
    client = AsyncMock()
    candidates = [entry(side=side) for side in ("YES", "NO") * 4]
    results = await asyncio.gather(
        *(execute_position(p, False, manager, client) for p in candidates)
    )
    assert results.count(True) == 1
    assert not client.mock_calls
    saved = rows(manager, "SELECT * FROM entry_previews")
    assert len(saved) == 1 and "sensitive" not in repr(saved)
    assert rows(manager, "SELECT intended_count, limit_price FROM entry_previews") == [(4, "0.41")]
    assert not any(p.live or p.id for p in candidates)
    no_accounting(manager)


@pytest.mark.asyncio
@pytest.mark.parametrize("old_live", [False, True])
@pytest.mark.parametrize("old_side", ["YES", "NO"])
async def test_preview_never_claims_changes_or_reclassifies_an_existing_row(
    manager, old_live, old_side
):
    legacy = entry(live=old_live, side=old_side)
    legacy.id = await manager.add_position(legacy)
    before = rows(manager, "SELECT * FROM positions")
    client = AsyncMock()
    assert not await execute_position(legacy, False, manager, client)
    assert not await execute_position(entry(), False, manager, client)
    assert rows(manager, "SELECT * FROM positions") == before
    assert not rows(manager, "SELECT * FROM entry_previews")
    assert not client.mock_calls


@pytest.mark.asyncio
async def test_preview_cannot_block_or_become_a_later_intent(manager):
    assert await execute_position(entry(), False, manager, AsyncMock())
    candidate = entry()
    candidate.id = await manager.add_position(candidate)
    assert candidate.id
    assert await manager.begin_entry(candidate, "fictional", 40)
    assert rows(manager, "SELECT state FROM entry_receipts") == [("pending",)]
    assert rows(manager, "SELECT live FROM positions") == [(0,)]
    assert len(rows(manager, "SELECT * FROM entry_previews")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"id": 1},
        {"live": True},
        {"live": 0},
        {"status": "closed"},
        {"exit_order_id": "x"},
        {"exit_request_id": "x"},
        {"exit_order_filled": 0},
        {"exit_order_read_failures": 1},
        {"side": "yes"},
        {"quantity": True},
        {"quantity": 1.5},
        {"quantity": 0},
        {"entry_price": 1},
        {"entry_price": float("nan")},
        {"entry_price": True},
        {"market_id": " bad "},
        {"market_id": ""},
    ],
)
async def test_preview_refuses_linked_or_malformed_candidates(manager, overrides):
    client = AsyncMock()
    assert await execute_position(entry(**overrides), False, manager, client) is False
    assert not rows(manager, "SELECT * FROM entry_previews")
    no_accounting(manager)
    assert not client.mock_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["allocation", "immediate"])
@pytest.mark.parametrize("start", [True, False, "false", 1, None])
async def test_inconsistent_or_changed_settings_abort_before_writing(
    manager, monkeypatch, route, start
):
    monkeypatch.setattr(settings.trading, "live_trading_enabled", start)
    monkeypatch.setattr(settings.trading, "paper_trading_mode", not start)
    client = FakeKalshi(legacy_market(40, 60))
    original = client.get_market

    async def change(*args, **kwargs):
        if type(start) is bool:
            settings.trading.live_trading_enabled = not start
            settings.trading.paper_trading_mode = start
        return await original(*args, **kwargs)

    client.get_market = change
    await evaluate(manager, client, route)
    assert not client.orders
    no_accounting(manager)
    assert not rows(manager, "SELECT * FROM entry_previews")


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["allocation", "immediate"])
async def test_two_flags_must_agree(manager, monkeypatch, route):
    monkeypatch.setattr(settings.trading, "live_trading_enabled", True)
    client = FakeKalshi(legacy_market(40, 60))
    await evaluate(manager, client, route)
    assert not client.orders
    no_accounting(manager)
    assert not rows(manager, "SELECT * FROM entry_previews")


@pytest.mark.asyncio
@pytest.mark.parametrize("live", ["false", 1, "true", None])
async def test_malformed_tracking_flags_cannot_do_any_exit_work(live):
    manager, client = AsyncMock(), AsyncMock()
    with patch("kalshi_toolbox.jobs.track.KalshiClient", return_value=client) as constructor:
        await run_tracking(manager, live=live)
        constructor.assert_not_called()
    for run in (place_profit_taking_orders, place_stop_loss_orders):
        assert (await run(manager, client, live=live))["orders_placed"] == 0
    assert not manager.mock_calls
    assert not client.mock_calls
