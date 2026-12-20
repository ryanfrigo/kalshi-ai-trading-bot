"""The guarded order's spend estimate must fit both cash and the position cap."""

from decimal import Decimal

import httpx
import pytest

from kalshi_toolbox import mcp_server as server
from kalshi_toolbox.agent.toolbelt import cap_count
from kalshi_toolbox.risk.risk_governor import equity_cents_from_balance
from kalshi_toolbox.utils.funding import estimate_entry_cents
from tests import test_mcp_mutating as exchange

ex = exchange.ex


def test_largest_affordable_lot_across_the_whole_cent_grid():
    for price in range(1, 100):
        for budget in (1, 3, 51, 98, 99, 100, 1193, 10000, 9999999):
            lots, _ = cap_count(10**9, price, 10**11, budget)
            if lots:
                assert estimate_entry_cents(lots, price / 100) <= budget
            assert estimate_entry_cents(lots + 1, price / 100) > budget


def test_one_cent_of_general_fee_can_use_the_last_cent_of_cash():
    assert cap_count(5, 99, 10000, 99)[0] == 0
    assert cap_count(5, 99, 10000, 100)[0] == 1


def test_exact_position_fraction_and_prior_commitment_bound_the_total():
    for pct in (0.07, 0.29, 0.55, 0.01, 0.075, 1.0):
        for committed in (0, 1, 19, 100, 5999):
            budget = max(0, int(Decimal(str(pct)) * 10000) - committed)
            size, _ = cap_count(10000, 50, 10000, 10000, pct, committed)
            if size:
                assert estimate_entry_cents(size, 0.50) <= budget
            assert estimate_entry_cents(size + 1, 0.50) > budget


@pytest.mark.parametrize("updates", [
    {"price_cents": True}, {"price_cents": 100}, {"price_cents": 0.4},
    {"count": True}, {"count": "9"}, {"count": 1.5}, {"count": 2**53},
    {"equity_cents": 100.5}, {"cash_cents": "100"}, {"cash_cents": 5000.5},
    {"committed_cents": -1000}, {"committed_cents": False},
    {"max_position_pct": True}, {"max_position_pct": 1.5},
    {"max_position_pct": float("nan")}, {"max_position_pct": float("inf")},
])
def test_malformed_inputs_never_create_capacity(updates):
    terms = dict(count=100, price_cents=50, equity_cents=10000, cash_cents=9999)
    size, why = cap_count(**{**terms, **updates})
    assert size == 0 and why


@pytest.mark.parametrize("pct", [-1, 0, True, float("nan"), float("inf"), 10**400])
async def test_unreadable_fraction_is_rejected_before_account_access(ex, pct):
    out = await server.trade("T-A", "yes", 1, max_position_pct=pct, confirm=True)
    assert not out["ok"] and not ex.log


@pytest.mark.parametrize("patch", [
    {"balance": True}, {"portfolio_value": 0.1}, {"balance": "10000"}, {"balance": -1},
    {"portfolio_value": -200}, {"error": "oops"}, {"success": False}, {"status_code": 503},
    {"balance_dollars": "2.01"}, {"portfolio_value_dollars": "0.0000"},
])
def test_invalid_equity_cannot_become_a_risk_baseline(patch):
    reply = {"balance": 11000, "portfolio_value": 12000, **patch}
    assert equity_cents_from_balance(reply) == 0


async def test_newer_smaller_equity_and_cash_bind_the_preview(ex, monkeypatch):
    original = ex.handle
    balances = [{"balance": 100000, "portfolio_value": 0},
                {"balance": 150, "portfolio_value": 850}]

    def read(request):
        if request.url.path.endswith("/balance"):
            return httpx.Response(200, json=balances.pop(0))
        return original(request)

    monkeypatch.setattr(ex, "handle", read)
    result = await server.trade("T-A", "yes", 20)
    assert result["count"] == 1 and result["estimated_debit_cents"] == 52
    assert result["estimated_fee_cents"] == 2 and not ex.posts


async def test_conflicting_second_cash_read_blocks_submission(ex, monkeypatch):
    original = ex.handle
    values = iter([{"balance": 100000, "portfolio_value": 0},
                   {"balance": 100000, "balance_dollars": "0.0000", "portfolio_value": 0}])

    def read(request):
        return httpx.Response(200, json=next(values, {"balance": 100000, "portfolio_value": 0})) if request.url.path.endswith("/balance") else original(request)

    monkeypatch.setattr(ex, "handle", read)
    result = await server.trade("T-A", "yes", 2, confirm=True)
    assert not result["ok"] and not ex.posts


async def test_both_preview_and_guarded_post_expose_the_same_estimate(ex):
    ex.balance, ex.portfolio_value = 2000, 98000
    for flag in (False, True):
        result = await server.trade("T-A", "yes", 50, confirm=flag)
        assert result["count"] == 38
        assert result["estimated_fee_cents"] == 67
        assert result["estimated_debit_cents"] == 1967
    assert [p["count"] for p in ex.posts] == ["38.00"]
