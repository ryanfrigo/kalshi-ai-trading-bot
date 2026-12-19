"""Fictional exchange and real temporary ledger for interrupted bot tasks."""
import asyncio
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiOrderBlocked
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.config.trading_mode import entry_mode, trading_scope
from kalshi_toolbox.jobs.execute import process_candidate, place_sell_limit_order
from kalshi_toolbox.utils.database import DatabaseManager
from tests.market_fixtures import active_market
from tests.test_exit_intents import Desk
from tests.test_preview_isolation import entry, rows, passing_checks
from tests.test_strategies_unified_immediate import FakeKalshi, alloc, make_opp, make_system


@pytest.fixture
async def shared(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.trading, "live_trading_enabled", True)
    monkeypatch.setattr(settings.trading, "paper_trading_mode", False)
    monkeypatch.setattr(settings.trading, "kelly_fraction", 0.25)
    monkeypatch.setattr(settings.trading, "max_single_position", 0.03)
    db = DatabaseManager(str(tmp_path / "holds.db"))
    await db.initialize()
    return db


def buyer():
    return FakeKalshi(
        {"market": active_market("MKT-1", bid="0.39", ask="0.41", yes_ask_size_fp="50.00")}
    )


@pytest.mark.parametrize("sale", [False, True])
@pytest.mark.parametrize(
    "phase",
    [
        "late",
        "incomplete",
        "cancel-submit",
        "cancel-commit",
        "commit-error",
        "conflict",
        "missing-ack",
        "truthy-ack",
        "cancel-claim",
        "refused",
        "refusal-record-lost",
        "acknowledged",
    ],
)
async def test_bot_writes_stop_on_interrupted_execution_or_receipt(shared, sale, phase):
    if sale:
        pos = entry(live=True)
        pos.id = await shared.add_position(pos)
        desk = Desk()
        operation = place_sell_limit_order(pos, 0.60, shared, desk, live=True)
    else:
        desk = buyer()
        operation = process_candidate(entry(), True, shared, desk)

    table = "exit_receipts" if sale else "entry_receipts"
    submit = desk.place_order
    desk.place_order = AsyncMock(side_effect=submit)
    if phase in {"refused", "refusal-record-lost"}:
        desk.place_order.side_effect = KalshiOrderBlocked("synthetic")
    elif phase == "late":
        desk.place_order.side_effect = TimeoutError
    elif phase == "cancel-submit":
        desk.place_order.side_effect = asyncio.CancelledError
    elif phase == "incomplete":
        desk.place_order = AsyncMock(return_value={"order_id": "partial-response"})

    finish = "finish_exit" if sale else "finish_entry"
    if phase in {"commit-error", "refusal-record-lost"}:
        setattr(shared, finish, AsyncMock(side_effect=OSError("synthetic")))
    elif phase == "cancel-commit":
        setattr(shared, finish, AsyncMock(side_effect=asyncio.CancelledError))
    elif phase in {"conflict", "missing-ack", "truthy-ack"}:
        result = {"conflict": False, "missing-ack": None, "truthy-ack": 1}[phase]
        setattr(shared, finish, AsyncMock(return_value=result))
    elif phase == "cancel-claim":
        begin = "begin_exit" if sale else "begin_entry"
        original = getattr(shared, begin)

        async def interrupted(*a):
            assert await original(*a)
            raise asyncio.CancelledError

        setattr(shared, begin, interrupted)

    with trading_scope(True):
        task = asyncio.create_task(operation)
        if phase.startswith("cancel-"):
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert (await task) is (phase == "acknowledged")
        stopped = phase not in {"refused", "acknowledged"}
        assert entry_mode() is (None if stopped else True)
        if stopped:
            other = buyer()
            other.get_market = AsyncMock()
            assert await process_candidate(entry(market_id="ANOTHER"), True, shared, other) is None
            other.get_market.assert_not_awaited()
            assert not other.orders
    assert entry_mode() is True
    assert desk.place_order.await_count == int(phase != "cancel-claim")
    if phase == "refused":
        assert rows(shared, f"SELECT state FROM {table}") == [("rejected",)]
    elif phase != "acknowledged":
        assert rows(shared, f"SELECT state FROM {table}")[0][0] in ("pending", "review")


async def test_an_unclear_result_stops_the_next_allocation_before_evaluating_it(shared):
    desk = buyer()
    desk.place_order = AsyncMock(side_effect=TimeoutError)
    plan = alloc()
    plan.allocations["ANOTHER"] = 0.1
    first = make_opp(0.4, 0.6)
    second = make_opp(0.4, 0.6, market_id="ANOTHER")
    shared.get_position_by_market_and_side = AsyncMock(wraps=shared.get_position_by_market_and_side)
    with passing_checks(), trading_scope(True):
        outcome = await make_system(shared, desk)._execute_portfolio_allocations(
            plan, [first, second]
        )
        assert outcome["failed_executions"] == 1
        assert entry_mode() is None
    assert all(
        call.args[0] != "ANOTHER" for call in shared.get_position_by_market_and_side.await_args_list
    )
    desk.place_order.assert_awaited_once()


@pytest.mark.parametrize("stop_during_budget_check", [False, True])
async def test_a_stopped_run_skips_new_ai_cycles(shared, monkeypatch, stop_during_budget_check):
    from unittest.mock import Mock
    from kalshi_toolbox import bot as module
    from kalshi_toolbox.config.trading_mode import stop_current_run

    bot = object.__new__(module.TradingBot)
    bot.logger = Mock()
    bot.shutdown_event = asyncio.Event()

    async def budget():
        stop_current_run()
        return True

    async def end_cycle(*args):
        bot.shutdown_event.set()

    bot._check_daily_ai_limits = AsyncMock(side_effect=budget)
    job = AsyncMock(return_value=None)
    monkeypatch.setattr(module, "run_trading_job", job)
    monkeypatch.setattr(module.asyncio, "sleep", end_cycle)
    with trading_scope(True):
        if not stop_during_budget_check:
            stop_current_run()
        await bot._run_trading_cycles(shared, None)
    assert bot._check_daily_ai_limits.await_count == int(stop_during_budget_check)
    job.assert_not_awaited()
