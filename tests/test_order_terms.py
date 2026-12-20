"""No real transport, credentials, governor records or order placement."""
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiClient, KalshiOrderNotSent, build_order_v2_payload
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.risk.risk_governor import GovernorDecision, RiskGovernor


ORDER = dict(ticker="EXAMPLE", client_order_id="demo-1", side="yes", action="buy",
             type_="market", count=1, yes_price=50)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(settings.trading, "max_position_size_pct", 10.0)
    monkeypatch.setattr(RiskGovernor, "check",
                        AsyncMock(return_value=GovernorDecision(False, [], 999, 999, 999)))
    c = KalshiClient.__new__(KalshiClient)
    c._make_authenticated_request = AsyncMock(return_value={"order_id": "TEST"})
    return c


@pytest.mark.parametrize("bad", [
    {"ticker": ""}, {"ticker": " "}, {"ticker": "A\nB"}, {"ticker": 5},
    {"ticker": "A/B"}, {"ticker": "A,B"},
    {"action": 0}, {"side": None}, {"side": ["yes"]}, {"client_order_id": False},
    {"type_": "martket"}, {"type_": ""}, {"type_": None}, {"type_": True},
    {"expiration_ts": 1000},
    *({"count": v} for v in (None, True, False, 0, -1, "1", float("nan"), float("inf"),
                             0.001, 0.019, 1.996, 2**53, 10**350)),
    *({"type_": "limit", "expiration_ts": v} for v in (0, True, -1, 1.5, "123", 2**63)),
])
async def test_invalid_terms_are_refused_before_account_access(client, bad):
    with pytest.raises(KalshiOrderNotSent):
        await client.place_order(**{**ORDER, **bad})
    client._make_authenticated_request.assert_not_called()
    RiskGovernor.check.assert_not_called()


@pytest.mark.parametrize("side", ["yes", "no"])
@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize("bad", [
    None, False, True, "5", 0, -1, 100, 101, 0.50, 50.0, 50.001, float("nan"), float("inf"),
])
async def test_invalid_or_ambiguous_cent_prices_never_reach_the_transport(client, side, action, bad):
    with pytest.raises(KalshiOrderNotSent):
        await client.place_order("EXAMPLE", "demo-2", side, action, 1, **{side + "_price": bad})
    client._make_authenticated_request.assert_not_called()
    RiskGovernor.check.assert_not_called()


@pytest.mark.parametrize("price", [40, 50])
async def test_do_not_silently_drop_a_second_price(client, price):
    with pytest.raises(KalshiOrderNotSent):
        await client.place_order(**ORDER, no_price=price)
    client._make_authenticated_request.assert_not_called()
    RiskGovernor.check.assert_not_called()


@pytest.mark.parametrize("bad", ["false", 1, None, "yes"])
def test_only_literal_booleans_for_reduce_only(bad):
    with pytest.raises(ValueError):
        build_order_v2_payload(**ORDER, reduce_only=bad)


@pytest.mark.parametrize("cap", [False, True, None, "10", 0, -1, 100.1, float("nan"), float("inf")])
async def test_corrupt_cap_stops_a_buy(client, monkeypatch, cap):
    monkeypatch.setattr(settings.trading, "max_position_size_pct", cap)
    with pytest.raises(KalshiOrderNotSent, match="POSITION_CAP"):
        await client.place_order(**ORDER)
    client._make_authenticated_request.assert_not_called()


@pytest.mark.parametrize("side", ["yes", "no"])
@pytest.mark.parametrize("cents, count, equity, cap", [
    (7, 10, 700, 10), (29, 0.01, 1, 29), (95, 1.5, 950, 15),
    (1, 1, 2000, 0.05), (99, 0.99, 1100, 8.91),
])
async def test_exact_principal_on_the_purchased_leg(client, monkeypatch, side, cents, count, equity, cap):
    monkeypatch.setattr(settings.trading, "max_position_size_pct", cap)
    RiskGovernor.check.return_value = GovernorDecision(False, [], equity, equity, equity)
    price = {side + "_price": cents}
    await client.place_order("EXAMPLE", "demo-3", side, "buy", count, **price)
    body = client._make_authenticated_request.await_args.kwargs["json_data"]
    assert body["count"] == f"{count:.2f}"
    assert body["price"] == f"0.{cents if side == 'yes' else 100-cents:02d}00"
    with pytest.raises(KalshiOrderNotSent, match="POSITION_CAP"):
        await client.place_order("EXAMPLE", "demo-4", side, "buy", round(count + 0.01, 2), **price)
    assert client._make_authenticated_request.await_count == 1


@pytest.mark.parametrize("side", ["yes", "no"])
async def test_a_fraction_of_a_cent_over_the_cap_is_blocked(client, side):
    with pytest.raises(KalshiOrderNotSent, match="POSITION_CAP"):
        await client.place_order("EXAMPLE", "demo-5", side, "buy", 2, **{side + "_price": 50})
    client._make_authenticated_request.assert_not_called()
