"""A host application can change decimal precision before importing or calling the toolkit."""

from decimal import Context, Decimal, Inexact, ROUND_DOWN, ROUND_UP, localcontext
from random import Random

import pytest

from kalshi_toolbox.agent.toolbelt import _committed_cents, cap_count, resolve_sell
from kalshi_toolbox.clients.kalshi_client import KalshiClient, KalshiOrderBlocked
from kalshi_toolbox.jobs.execute import _sellable_contracts
from kalshi_toolbox.risk.risk_governor import configured_limits, evaluate_risk
from kalshi_toolbox.utils.balances import balance_cents, signed_count
from kalshi_toolbox.utils.exposure import holding_cost, resting_cost
from tests.test_exposure_evidence import reads
from tests.test_reduce_only_exit import _gov
from tests.test_risk_gate_fail_closed import _client_with_mocked_request, _healthy_decision, _place


@pytest.fixture(params=["one", "down", "up", "trap"])
def host(request):
    ctx = Context(prec=1)
    if request.param == "trap":
        ctx.traps[Inexact] = True
    elif request.param != "one":
        ctx.prec = 2
        ctx.rounding = ROUND_DOWN if request.param == "down" else ROUND_UP
    with localcontext(ctx) as active:
        yield
        assert active.prec == ctx.prec and active.rounding == ctx.rounding
        assert not active.flags[Inexact]


def test_money_is_floored_and_signed_inventory_keeps_its_fraction(host):
    row = {"balance_dollars": "2.989999", "portfolio_value_dollars": "0.0299"}
    assert balance_cents(row) == (298, 2)
    assert balance_cents(dict(row, balance=298)) == (298, 2)
    with pytest.raises(ValueError):
        balance_cents(dict(row, balance=300))
    assert signed_count("-1.99") == Decimal("-1.99")
    assert resolve_sell("-1.99") == ("no", 1)
    assert resolve_sell("3.99") == ("yes", 3)


def test_fractional_percent_threshold_and_position_cap_remain_exact(host):
    assert cap_count(100, 10, 999, 999)[0] == 9
    assert cap_count(100, 1, 999, 999, max_position_pct=0.029)[0] == 28
    assert evaluate_risk(850, 1000, 1000, 15, 90).halted
    assert not evaluate_risk(851, 1000, 1000, 15, 90).halted
    assert evaluate_risk(8766, 9000, 10000, 90, 12.34).halted
    assert not evaluate_risk(8767, 9000, 10000, 90, 12.34).halted


def test_decimal_setting_is_converted_to_percentage_points_once(host, monkeypatch):
    from kalshi_toolbox.config import settings as cfg

    monkeypatch.setattr(cfg, "max_drawdown", 0.1234)
    assert configured_limits()[1] == 12.34


def test_governor_comparison_never_rounds_cost_or_cap_before_comparing(host, monkeypatch):
    from kalshi_toolbox.config.settings import settings

    monkeypatch.setattr(settings.trading, "max_position_size_pct", 10)
    client = _client_with_mocked_request()
    with _gov(_healthy_decision(999)), pytest.raises(KalshiOrderBlocked, match="POSITION_CAP"):
        _place(client, "buy", count=10, yes_price=10)
    client._make_authenticated_request.assert_not_awaited()
    with _gov(_healthy_decision(1000)):
        _place(client, "buy", count=10, yes_price=10)
    client._make_authenticated_request.assert_awaited_once()


def test_large_whole_sell_matches_the_precise_wire_count(host):
    limit = Decimal("9007199254740992.00")
    assert not KalshiClient._within_held(9007199254740993, limit)
    assert KalshiClient._within_held(9007199254740992, limit)
    assert KalshiClient._within_held(3.25, Decimal("3.259"))
    assert not KalshiClient._within_held(3.26, Decimal("3.259"))
    assert not KalshiClient._within_held(1, True)
    assert not KalshiClient._within_held(10**1000, Decimal("100"))


def test_against_integer_units_across_cap_and_halt_boundaries(host):
    rng = Random(3021)
    for _ in range(250):
        equity = rng.randrange(1, 10**13)
        bps = rng.randrange(1, 10001)
        price = rng.randrange(1, 100)
        held = rng.randrange(0, equity // 4 + 1)
        expected = max(0, equity * bps // 10000 - held) // price
        assert cap_count(10**16, price, equity, 10**18, bps / 10000, held)[0] == expected
        loss = (equity * bps + 9999) // 10000
        for amount in [loss - 1, loss]:
            decision = evaluate_risk(equity - amount, equity, equity, bps / 100, bps / 100)
            assert decision.halted == (amount * 10000 >= equity * bps)


@pytest.mark.asyncio
async def test_partial_resting_exposure_and_sellable_inventory(host):
    position = {"ticker": "M", "position_fp": "-1.99", "market_exposure_dollars": "1.233333"}
    order = {
        "ticker": "M",
        "order_id": "o1",
        "remaining_count_fp": "0.11",
        "outcome_side": "yes",
        "initial_count_fp": "1.21",
        "fill_count_fp": "1.10",
        "yes_price_dollars": "0.7100",
        "yes_price": 71,
        "no_price_dollars": "0.2900",
    }
    client = reads(positions=[position], orders=[order])
    assert await client._held_on_side("M", "no") == Decimal("1.99")
    assert await _sellable_contracts(client, "M", "no") == 1.88
    # max(1.233333, 1.99 * .60) + max(.11 * .71, .11 * .60) = 1.311433
    assert await _committed_cents(client, "M", 60) == 132
    with pytest.raises(ValueError):
        resting_cost(dict(order, initial_count_fp="1.20"))
    with pytest.raises(ValueError):
        resting_cost(dict(order, no_price_dollars="0.2901"))
    with pytest.raises(ValueError):
        holding_cost(dict(position, market_exposure=124), "M")
    client.place_order.assert_not_awaited()
