"""Regression cases for shared sizing across immediate and planned entries."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from kalshi_toolbox.strategies.portfolio.immediate import _evaluate_immediate_trade
from kalshi_toolbox.strategies.portfolio.models import DirectionalActivity
from kalshi_toolbox.strategies.unified_trading_system import TradingSystemConfig, UnifiedAdvancedTradingSystem
from tests import test_strategies_unified_immediate as immediate
from tests.test_strategies_unified_immediate import (
    Captured, FakeKalshi, alloc, legacy_market, make_opp, make_system, run,
)

# Share only the isolated account and settings fixtures with the immediate entry tests.
db = immediate.db
sane_settings = immediate.sane_settings


@pytest.mark.parametrize("cap", [0, -1, True, float("inf"), float("nan"), 0.01, "1000"])
def test_account_cash_cannot_override_the_requested_budget(db, cap):
    client = FakeKalshi(legacy_market(40, 60))
    with Captured() as c:
        run(_evaluate_immediate_trade(make_opp(0.40, 0.60), db, client, cap))
    c.execute.assert_not_awaited()


def test_immediate_sizing_uses_the_smaller_strategy_budget(db):
    client = FakeKalshi(legacy_market(40, 60), balance_cents=1_000_000, portfolio_cents=1_000_000)
    with Captured() as c:
        run(_evaluate_immediate_trade(make_opp(0.40, 0.60), db, client, 100))
    assert c.position.quantity == 7


@pytest.mark.parametrize("bad", [
    {}, {"error": "ignored", "balance": 10000, "portfolio_value": 0},
    {"balance": True, "portfolio_value": 0}, {"balance": -1, "portfolio_value": 40000},
    {"balance": 10000, "portfolio_value": float("nan")}, {"balance": 10000},
    {"portfolio_value": 40000}, {"balance": 10000, "portfolio_value": -1},
    {"balance": 10000, "portfolio_value": 0, "balance_dollars": "1.0000"},
    {"balance": 10000, "portfolio_value": 100, "portfolio_value_dollars": "2.0000"},
    {"balance": 10000, "portfolio_value": 100, "portfolio_value_dollars": "NaN"},
])
def test_malformed_balance_cannot_fund_either_path(db, bad):
    client = FakeKalshi(legacy_market(40, 60))
    client.get_balance = AsyncMock(return_value=bad)
    system = UnifiedAdvancedTradingSystem(db, client, MagicMock())
    run(system.async_initialize())
    assert system.total_capital == system.directional_capital == system.market_making_capital == 0
    with Captured() as c:
        run(_evaluate_immediate_trade(make_opp(0.40, 0.60), db, client, 1000))
    c.execute.assert_not_awaited()


@pytest.mark.parametrize("page", [
    None, {}, {"market_positions": [], "cursor": "next"},
    {"market_positions": None, "cursor": ""}, {"event_positions": [None], "cursor": ""},
    {"market_positions": [], "cursor": "", "error": "incomplete"},
])
def test_incomplete_account_page_preserves_no_budget(db, page):
    client = FakeKalshi(legacy_market(40, 60))
    system = UnifiedAdvancedTradingSystem(db, client, MagicMock())
    run(system.async_initialize())
    assert system.directional_capital > 0
    client.get_positions = AsyncMock(return_value=page)
    run(system.async_initialize())
    assert system.total_capital == system.directional_capital == system.market_making_capital == 0


@pytest.mark.parametrize("part", [-0.01, True, 1.01, 0.8, float("nan"), float("inf"), "0.5"])
def test_budget_fractions_must_be_finite_and_sum_to_at_most_one(db, part):
    config = TradingSystemConfig(directional_trading_allocation=part, market_making_allocation=0.3)
    system = UnifiedAdvancedTradingSystem(db, FakeKalshi(None), MagicMock(), config)
    run(system.async_initialize())
    assert system.directional_capital == system.market_making_capital == 0


def test_round_each_budget_down_and_leave_residual_cash_unassigned(db):
    client = FakeKalshi(None)
    client.get_balance = AsyncMock(return_value={
        "balance": 101, "balance_dollars": "1.0100",
        "portfolio_value": 200, "portfolio_value_dollars": "2.0099",
    })
    config = TradingSystemConfig(directional_trading_allocation=0.7, market_making_allocation=0.3)
    system = UnifiedAdvancedTradingSystem(db, client, MagicMock(), config)
    run(system.async_initialize())
    assert system.total_capital == 3.01
    assert (system.market_making_capital, system.directional_capital) == (0.30, 0.70)


def test_zero_cash_skips_both_model_paths(db):
    system = UnifiedAdvancedTradingSystem(db, FakeKalshi(None, balance_cents=0, portfolio_cents=10000), MagicMock())
    run(system.async_initialize())
    system._run_cycle = AsyncMock()
    run(system.execute_unified_trading_strategy())
    system._run_cycle.assert_not_awaited()


def test_a_second_entry_cannot_spend_cash_committed_to_a_preview(db):
    client = FakeKalshi(legacy_market(40, 60))
    system = make_system(db, client, directional=100)
    activity = DirectionalActivity()
    with Captured() as c:
        run(_evaluate_immediate_trade(make_opp(0.40, 0.60), db, client, 100, entries=activity))
        assert c.position.quantity == 7
        assert activity.committed_cents == 287 + 12
        next_opp = make_opp(0.40, 0.60, market_id="NEXT")
        result = run(system._execute_portfolio_allocations(alloc("NEXT", frac=0.98), [next_opp], entries=activity))
    assert c.execute.await_count == 1
    assert result["positions_created"] == result["paper_previews"] == 0
    assert activity.committed_cents == 299


def test_plans_cannot_oversubscribe_the_same_budget(db):
    system = make_system(db, FakeKalshi(legacy_market(40, 60)), directional=100)
    plan = alloc(frac=0.6)
    plan.allocations["NEXT"] = 0.6
    with Captured() as c:
        run(system._execute_portfolio_allocations(plan, [make_opp(0.40, 0.60), make_opp(0.40, 0.60, market_id="NEXT")]))
    c.execute.assert_not_awaited()


def test_estimate_at_whole_cents_matches_the_public_general_fee_calculator():
    from kalshi_toolbox.utils.fees import taker_fee
    from kalshi_toolbox.utils.funding import estimate_entry_cents

    for count in (1, 2, 7, 13, 30, 100, 379, 1000):
        for cents in range(1, 100):
            expected = count * cents + round(taker_fee(count, cents / 100) * 100)
            assert estimate_entry_cents(count, cents / 100) == expected


@pytest.mark.parametrize("value", [None, True, "0.25", float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_sizing_parameters_do_not_default_to_an_order(db, value, monkeypatch):
    from kalshi_toolbox.config.settings import settings

    for key in ("kelly_fraction", "max_single_position"):
        with monkeypatch.context() as m, Captured() as c:
            m.setattr(settings.trading, key, value)
            client = FakeKalshi(legacy_market(40, 60))
            run(_evaluate_immediate_trade(make_opp(0.40, 0.60), db, client, 1000))
        c.execute.assert_not_awaited()


def test_one_cycle_reserves_full_attempt_when_the_reply_is_uncertain(db, monkeypatch):
    from tests.entry_fakes import enable_fixture_mode

    enable_fixture_mode(monkeypatch)
    client = FakeKalshi(legacy_market(40, 60))
    client.place_order = AsyncMock(side_effect=TimeoutError())
    activity = DirectionalActivity()
    with Captured() as c:
        c.execute.side_effect = TimeoutError()
        run(_evaluate_immediate_trade(make_opp(0.40, 0.60), db, client, 100, entries=activity))
    c.execute.assert_awaited_once()
    assert activity.committed_cents == 299 and activity.fills == activity.previews == 0


def test_process_decimal_precision_cannot_expand_the_available_budget():
    from decimal import localcontext

    from kalshi_toolbox.utils.funding import Funding, budget_cents, valid_fractions

    with localcontext() as context:
        context.prec = 1
        assert budget_cents(0.49) == 49
        assert not valid_fractions([0.50, 0.501])
        assert Funding(199, 200).split(0.5, 0.5) == (0.99, 0.99)
