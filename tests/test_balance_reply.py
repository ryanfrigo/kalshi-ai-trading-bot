"""Never treat fields on an error or partial balance reply as spendable cash."""

from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError, KalshiClient
from kalshi_toolbox.risk.risk_governor import RiskGovernor
from kalshi_toolbox.utils.balances import amount_cents, balance_cents, portfolio_dollars

SAMPLE = "fictional-sensitive-field"
BAD = [
    {"error": {"message": SAMPLE}},
    {"error": None},
    {"empty_body": True},
    {"status_code": 206},
    {"status_code": 504},
    {"status_code": "200"},
    {"status_code": 200.0},
    {"status_code": None},
    {"success": False},
    {"updated_ts": "1760000000"},
    {"updated_ts": -1},
    {"updated_ts": True},
    {"updated_ts": 2**63},
    {"subaccount": 0, "subaccount_number": 1},
    {"subaccount": 3, "subaccount_number": 0},
    *[
        {key: value}
        for key in ("subaccount", "subaccount_number", "exchange_index")
        for value in (None, False, 0.0, "0", 1, -1, SAMPLE)
    ],
]


@pytest.mark.parametrize("patch", BAD)
@pytest.mark.parametrize("fixed", [False, True])
async def test_old_figures_cannot_outlive_a_failed_reply(patch, fixed, tmp_path):
    reply = {"balance": 12500, "portfolio_value": 850, **patch}
    if fixed:
        reply.update(balance_dollars="125.000001", portfolio_value_dollars="8.5000")
    client = AsyncMock()
    client._make_authenticated_request.return_value = reply
    client.get_balance.return_value = reply
    governor = RiskGovernor(
        client, state_path=tmp_path / "baseline", halt_flag_path=tmp_path / "halt"
    )
    await governor.check(current_equity_cents=10000)
    before = governor.state_path.read_bytes()
    decision = await governor.check()
    assert decision.halted and decision.reasons[0].startswith("EQUITY_UNREADABLE")
    assert governor.state_path.read_bytes() == before
    for fn, args in (
        (amount_cents, ("balance",)),
        (amount_cents, ("portfolio_value",)),
        (balance_cents, ()),
        (portfolio_dollars, ([],)),
    ):
        with pytest.raises(ValueError) as failure:
            fn(reply, *args)
        assert SAMPLE not in str(failure.value)
    with pytest.raises(KalshiAPIError) as caught:
        await KalshiClient.get_balance(client)
    assert SAMPLE not in str(caught.value)
    client._make_authenticated_request.assert_awaited_once_with(
        "GET", "/trade-api/v2/portfolio/balance"
    )


@pytest.mark.parametrize("field", ["balance", "portfolio_value"])
@pytest.mark.parametrize("value", [2**63, 10**400])
def test_cents_cannot_overflow_the_documented_integer_range(field, value):
    with pytest.raises(ValueError):
        amount_cents({field: value}, field)


@pytest.mark.parametrize("field", ["balance", "portfolio_value"])
def test_dollar_alias_stays_in_the_same_range_as_the_cent_field(field):
    key = field + "_dollars"
    assert amount_cents({key: "92233720368547758.079999"}, field) == 2**63 - 1
    with pytest.raises(ValueError):
        amount_cents({key: "92233720368547758.080000"}, field)


async def test_successful_adapter_keeps_unknown_metadata_and_never_changes_the_source():
    client = AsyncMock()
    reply = dict(
        status_code=200,
        success=True,
        empty_body=False,
        balance_dollars="1.1300",
        portfolio_value=3,
        updated_ts=1760000000,
        future_field={"n": 42},
    )
    client._make_authenticated_request.return_value = reply
    assert await KalshiClient.get_balance(client) == {**reply, "balance": 113}
    assert "balance" not in reply
    assert balance_cents(reply) == (113, 3)


def test_explicit_primary_scope_keeps_the_reported_cash_and_mark():
    # The breakdown aggregates other subaccounts and cannot replace the requested balance.
    response = {
        "balance": 1402,
        "portfolio_value_dollars": "8.050001",
        "subaccount": 0,
        "subaccount_number": 0,
        "exchange_index": 0,
        "balance_breakdown": [
            {"exchange_index": 0, "balance": "317.00"},
            {"exchange_index": 1, "balance": "444.00"},
        ],
    }
    assert balance_cents(response) == (1402, 805)
