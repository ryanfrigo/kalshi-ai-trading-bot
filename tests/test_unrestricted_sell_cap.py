"""A buy and the equivalent unrestricted sell must hit the same principal limit."""

from decimal import Inexact, ROUND_DOWN, localcontext
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiOrderBlocked
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.risk.risk_governor import RiskGovernor
from tests.test_risk_gate_wiring import TICKER, _client, _ok


def controlled(monkeypatch, equity=1_000):
    monkeypatch.setattr(settings.trading, "max_position_size_pct", 10)
    monkeypatch.setattr(RiskGovernor, "check", AsyncMock(return_value=_ok(equity)))
    return _client()


async def attempt(client, side, price, count, *, action="sell", kind="limit", reduce_only=False):
    return await client.place_order(
        ticker=TICKER,
        client_order_id="sample",
        side=side,
        action=action,
        type_=kind,
        count=count,
        reduce_only=reduce_only,
        **{side.lower() + "_price": price},
    )


@pytest.mark.parametrize("side", ["yes", "no", "YES", "NO"])
@pytest.mark.parametrize("kind", ["market", "limit"])
@pytest.mark.parametrize("price,count", [(99, 100), (90, 10), (20, 1.25), (75, 4)])
async def test_ordinary_sell_uses_the_cost_of_the_opposite_leg(
    monkeypatch, side, kind, price, count
):
    client = controlled(monkeypatch)
    # Exactly 100 cents of principal, then one hundredth of a contract over.
    with localcontext() as ctx:
        ctx.prec = 2
        ctx.rounding = ROUND_DOWN
        ctx.traps[Inexact] = True
        await attempt(client, side, price, count, kind=kind)
        with pytest.raises(KalshiOrderBlocked, match="^POSITION_CAP$"):
            await attempt(client, side, price, count + 0.01, kind=kind)
    assert len(client.posts) == 1 and "reduce_only" not in client.posts[0]


@pytest.mark.parametrize("side", ["yes", "no"])
async def test_equivalent_requests_agree_on_every_cent_price(monkeypatch, side):
    client = controlled(monkeypatch)
    opposite = "no" if side == "yes" else "yes"
    for price in range(1, 100):
        count = 100 // (100 - price)
        client.posts.clear()
        await attempt(client, side, price, count)
        await attempt(client, opposite, 100 - price, count, action="buy")
        assert client.posts[0] == client.posts[1]
        for order_side, limit, action in ((side, price, "sell"), (opposite, 100 - price, "buy")):
            with pytest.raises(KalshiOrderBlocked, match="POSITION_CAP"):
                await attempt(client, order_side, limit, count + 1, action=action)
        assert len(client.posts) == 2


@pytest.mark.parametrize("value", [True, 0, -1, None, float("nan"), 101])
async def test_a_missing_or_invalid_position_cap_blocks_ordinary_sells(monkeypatch, value):
    client = controlled(monkeypatch)
    monkeypatch.setattr(settings.trading, "max_position_size_pct", value)
    with pytest.raises(KalshiOrderBlocked, match="RISK_GATE_UNAVAILABLE"):
        await attempt(client, "yes", 99, 1)
    assert not client.posts


@pytest.mark.parametrize("side,holding", [("yes", "500.00"), ("no", "-500.00")])
async def test_only_verified_reductions_can_exceed_the_cap(monkeypatch, side, holding):
    client = controlled(monkeypatch)
    client.get_positions = AsyncMock(
        return_value={
            "cursor": "",
            "market_positions": [{"ticker": TICKER, "position_fp": holding}],
        }
    )
    client.get_orders = AsyncMock(return_value={"cursor": "", "orders": []})
    with pytest.raises(KalshiOrderBlocked, match="POSITION_CAP"):
        await attempt(client, side, 90, 500)
    await attempt(client, side, 90, 500, reduce_only=True)
    assert len(client.posts) == 1
    assert client.posts[0]["reduce_only"] is True
    assert client.posts[0]["time_in_force"] == "immediate_or_cancel"
    client.get_orders.return_value = {"orders": []}
    with pytest.raises(KalshiOrderBlocked, match="RISK_GATE_UNAVAILABLE"):
        await attempt(client, side, 90, 500, reduce_only=True)
    assert len(client.posts) == 1
