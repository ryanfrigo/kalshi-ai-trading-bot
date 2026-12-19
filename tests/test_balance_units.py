"""Fixed-point and legacy balance fixtures. No API requests."""

from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.risk.risk_governor import RiskGovernor, equity_cents_from_balance
from kalshi_toolbox.utils.balances import amount_cents, balance_cents


@pytest.mark.parametrize(
    "reply",
    [
        {"balance": 123, "portfolio_value": 2},
        {"balance_dollars": "1.2399", "portfolio_value_dollars": "0.0299"},
        {"balance_dollars": "1.239999", "portfolio_value_dollars": "0.029999"},
        {"balance": 123, "portfolio_value_dollars": "0.02"},
        {
            "balance": 123,
            "balance_dollars": "1.23",
            "portfolio_value": 2,
            "portfolio_value_dollars": "0.0200",
        },
    ],
)
def test_snapshot_is_conservative_in_each_unit(reply):
    assert balance_cents(reply) == (123, 2)
    assert equity_cents_from_balance(reply) == 125


@pytest.mark.parametrize(
    "amount,expected", [("0", 0), ("1", 100), ("1.2", 120), ("0.29", 29), ("0.0099", 0)]
)
def test_floor_without_floating_point(amount, expected):
    assert amount_cents({"balance_dollars": amount}, "balance") == expected


@pytest.mark.parametrize(
    "reply",
    [
        None,
        {"balance": -1, "portfolio_value": 20},
        {"balance": True, "portfolio_value": 2},
        {"balance": 4.7, "portfolio_value": 2},
        {"balance": "1", "portfolio_value": 0},
        {"balance": 4, "balance_dollars": "4.00", "portfolio_value": 0},
        {"balance": 4, "portfolio_value": 2, "portfolio_value_dollars": "0.01"},
        *[
            {"balance": 4, "portfolio_value_dollars": x}
            for x in [None, [], " 0", ".3", "1.0300001", "1e2", "-0.1", "NaN", "Infinity", 4, True]
        ],
    ],
)
async def test_corrupt_or_inconsistent_units_cannot_reset_risk(reply, tmp_path):
    client = AsyncMock()
    client.get_balance.return_value = reply
    state = tmp_path / "baseline.json"
    governor = RiskGovernor(client, state_path=str(state), halt_flag_path=str(tmp_path / "stop"))
    await governor.check(current_equity_cents=250)
    baseline = state.read_bytes()
    with pytest.raises(ValueError):
        balance_cents(reply)
    decision = await governor.check()
    assert decision.halted and decision.reasons[0].startswith("EQUITY_UNREADABLE")
    assert state.read_bytes() == baseline


async def test_client_preserves_fixed_point_fields_and_supports_older_callers():
    original = {"balance": 5, "portfolio_value_dollars": "9.1973"}
    client = AsyncMock()
    client._make_authenticated_request.return_value = original
    result = await KalshiClient.get_balance(client)
    assert result == {**original, "portfolio_value": 919}
    assert "portfolio_value" not in original
    client._make_authenticated_request.assert_awaited_once_with(
        "GET", "/trade-api/v2/portfolio/balance"
    )
