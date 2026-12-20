"""The private status tool must not report partial pages or invent zeros."""

import json
from decimal import Inexact, localcontext
from unittest.mock import AsyncMock, patch

import pytest
from mcp.server.fastmcp.exceptions import ToolError

import kalshi_toolbox.mcp_server as server


def event(**changes):
    return {
        "event_ticker": "DEMO",
        "total_cost_dollars": "0.6500",
        "total_cost_shares_fp": "3.25",
        "event_exposure_dollars": "0.100025",
        "realized_pnl_dollars": "-0.120001",
        "fees_paid_dollars": "0.000009",
        **changes,
    }


def position(**changes):
    return {"ticker": "DEMO-A", "position_fp": "-1.25", "exchange_index": 0, **changes}


def page(**changes):
    return {"event_positions": [event()], "market_positions": [position()], "cursor": "", **changes}


@pytest.fixture
def account():
    fake = AsyncMock()
    fake.get_balance.return_value = {"balance": 1706, "portfolio_value": 108}
    fake.get_positions.return_value = page()
    with patch("kalshi_toolbox.clients.kalshi_client.KalshiClient", return_value=fake):
        yield fake
    fake.close.assert_awaited_once()
    assert {call[0] for call in fake.method_calls} <= {"get_balance", "get_positions", "close"}


async def test_fractional_amounts_and_signed_profit_are_before_fees(account):
    with localcontext() as context:
        context.prec = 2
        context.traps[Inexact] = True
        result = await server.status()
    assert result == {
        "cash": 17.06,
        "portfolio": 1.08,
        "equity": 18.14,
        "open_market_count": 1,
        "realized_pnl_basis": "before_fees",
        "active_positions": [
            {
                "event": "DEMO",
                "exposure": 0.100025,
                "cost": 0.65,
                "realized_pnl": -0.120001,
                "fees": 0.000009,
            }
        ],
    }
    json.dumps(result, allow_nan=False)


async def test_zero_cost_does_not_imply_no_contracts(account):
    account.get_positions.return_value = page(
        event_positions=[event(event_exposure_dollars="0.00")]
    )
    result = await server.status()
    assert result["active_positions"] == []
    assert result["open_market_count"] == 1


async def test_explicit_empty_book_and_zero_mark_are_valid(account):
    account.get_balance.return_value = {"balance": 0, "portfolio_value": 0}
    account.get_positions.return_value = page(event_positions=[], market_positions=[])
    result = await server.status()
    assert result["active_positions"] == [] and result["open_market_count"] == 0


@pytest.mark.parametrize(
    "field,value",
    [(field, value) for field in event() for value in (None, False, 0, "", "\n", "PRIVATE CONTENT")]
    + [
        (field, value)
        for field in event()
        if field != "event_ticker"
        for value in ("NaN", "Infinity", "1e-2")
    ]
    + [("event_ticker", "<PRIVATE>"), ("event_ticker", "X" * 129)],
)
async def test_bad_event_field_cannot_hide_a_position_or_fill_in_a_zero(account, field, value):
    account.get_positions.return_value = page(event_positions=[event(**{field: value})])
    with pytest.raises(RuntimeError, match="Portfolio status unavailable") as err:
        await server.status()
    assert "PRIVATE" not in str(err.value)


@pytest.mark.parametrize("field", list(event()))
async def test_no_guess_when_a_required_field_is_missing_even_on_a_flat_row(account, field):
    row = event(event_exposure_dollars="0", event_ticker="DONE")
    del row[field]
    account.get_positions.return_value = page(event_positions=[event(), row])
    with pytest.raises(RuntimeError, match="Portfolio status unavailable"):
        await server.status()


@pytest.mark.parametrize(
    "changes",
    [
        {"fees_paid_dollars": "-0.01"},
        {"total_cost_dollars": "-0.05"},
        {"event_exposure_dollars": "-0.50"},
        {"realized_pnl_dollars": "--1"},
        {"realized_pnl_dollars": "0.0000001"},
        {"total_cost_shares_fp": "1.001"},
        {"realized_pnl_dollars": "99999999999999999.01"},
        {"fees_paid": 0},
        {"total_cost": 64},
        {"total_cost_shares": 3},
        {"event_exposure": 10},
        {"realized_pnl": -12},
        {"subaccount": 1},
        {"exchange_index": True},
    ],
)
async def test_unsupported_or_contradictory_event(account, changes):
    account.get_positions.return_value = page(event_positions=[event(**changes)])
    with pytest.raises(RuntimeError, match="Portfolio status unavailable"):
        await server.status()


@pytest.mark.parametrize(
    "change",
    [
        {"event_positions": []},
        {"event_positions": [event(), None]},
        {"event_positions": [event(), event()]},
        {"market_positions": None},
        {"market_positions": []},
        {"market_positions": [position(position_fp="0.00")]},
        {"market_positions": [position(), position()]},
        {"market_positions": [position(), None]},
        {"market_positions": [position(position_fp=1)]},
        {"market_positions": [position(position=1)]},
        {"market_positions": [position(exchange_index=1)]},
        {"market_positions": [position(subaccount=True)]},
        {"subaccount_number": 2},
        {"status_code": 206},
        {"success": False},
    ],
)
async def test_inconsistent_or_incomplete_page(account, change):
    account.get_positions.return_value = page(**change)
    with pytest.raises(RuntimeError, match="Portfolio status unavailable"):
        await server.status()


@pytest.mark.parametrize("market", [True, False])
async def test_duplicates_across_pages_are_never_added_or_dropped(account, market):
    account.get_positions.side_effect = [
        page(cursor="next"),
        page(
            market_positions=[position(ticker="DEMO-A" if market else "DEMO-B")],
            event_positions=[event(event_ticker="SECOND" if market else "DEMO")],
        ),
    ]
    with pytest.raises(RuntimeError, match="Portfolio status unavailable"):
        await server.status()
    assert account.get_positions.await_count == 2


async def test_rounding_away_a_cent_is_not_a_valid_balance(account):
    account.get_balance.return_value = {"balance": 10**18 + 1, "portfolio_value": 100}
    with pytest.raises(RuntimeError, match="Portfolio status unavailable"):
        await server.status()


@pytest.mark.parametrize("step", ["get_balance", "get_positions", "close"])
@pytest.mark.parametrize("kind", [ConnectionError, RuntimeError, ValueError])
async def test_mcp_errors_do_not_repeat_paths_or_identifiers(account, step, kind):
    getattr(account, step).side_effect = kind("PRIVATE LOCAL DETAIL")
    with pytest.raises(ToolError) as error:
        await server.mcp.call_tool("status", {})
    assert "PRIVATE" not in str(error.value)
    assert "Portfolio status unavailable" in str(error.value)


@pytest.mark.parametrize("extra", [{"subaccount": 1}, {"exchange_index": False}])
async def test_unsupported_balance_scope_does_not_trigger_a_positions_read(account, extra):
    account.get_balance.return_value.update(extra)
    with pytest.raises(RuntimeError, match="Portfolio status unavailable"):
        await server.status()
    account.get_positions.assert_not_awaited()


async def test_no_mark_without_a_market_list(account):
    account.get_positions.return_value = page(event_positions=[], market_positions=[])
    with pytest.raises(RuntimeError, match="Portfolio status unavailable"):
        await server.status()


async def test_many_markets_one_event_and_consistent_prior_units(account):
    row = event(
        total_cost=65,
        total_cost_shares_fp="3.00",
        total_cost_shares=3,
        event_exposure_dollars="0.10",
        event_exposure=10,
        realized_pnl_dollars="-0.12",
        realized_pnl=-12,
        fees_paid_dollars="0.00",
        fees_paid=0,
    )
    account.get_positions.return_value = page(
        event_positions=[row],
        market_positions=[
            position(),
            position(ticker="DEMO-B", position_fp="0.05"),
            position(ticker="DONE", position_fp="0"),
        ],
    )
    result = await server.status()
    assert result["open_market_count"] == 2
    assert len(result["active_positions"]) == 1
    assert result["active_positions"][0]["fees"] == 0.0


async def test_tool_error_excludes_private_client_setup_details():
    with patch(
        "kalshi_toolbox.clients.kalshi_client.KalshiClient",
        side_effect=OSError("PRIVATE SETUP DETAIL"),
    ):
        with pytest.raises(ToolError) as error:
            await server.mcp.call_tool("status", {})
    assert "PRIVATE" not in str(error.value)
    assert "Portfolio status unavailable" in str(error.value)
