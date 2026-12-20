"""The same conflicting response must block all exposure and inventory paths."""

from decimal import Decimal
from unittest.mock import AsyncMock, Mock

import pytest

from kalshi_toolbox.agent.toolbelt import _committed_cents, close_position
from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.jobs.execute import _read_ticker_state, _sellable_contracts
from kalshi_toolbox.strategies.portfolio.immediate import holds_or_rests_opposite_side


@pytest.mark.asyncio
async def test_a_resting_fraction_cannot_be_rounded_back_into_sellable_inventory():
    c = reads(
        positions=[{"ticker": "M", "position_fp": "10000000000000000.00"}],
        orders=[{"ticker": "M", "outcome_side": "no", "remaining_count_fp": "0.01"}],
    )
    assert await _sellable_contracts(c, "M", "yes") is None
    c.place_order.assert_not_awaited()


def reads(*, positions=None, orders=None):
    c = object.__new__(KalshiClient)
    c.get_positions = AsyncMock(return_value={"market_positions": positions or [], "cursor": ""})
    c.get_orders = AsyncMock(return_value={"orders": orders or [], "cursor": ""})
    c.place_order = AsyncMock(side_effect=AssertionError("forbidden"))
    c.get_market = AsyncMock(side_effect=AssertionError("not enough evidence for pricing"))
    return c


def empty_db():
    db = AsyncMock()
    db.get_position_by_market_and_side.return_value = None
    return db


BAD_SCOPES = [
    {"market_ticker": "OTHER"},
    {"ticker": "OTHER", "market_ticker": "M"},
    {"ticker": "  "},
    {"ticker": None},
    {"subaccount": 1},
    {"subaccount_number": False},
    {"exchange_index": True},
    {"exchange_index": 3},
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    BAD_SCOPES
    + [
        {"position": 1},
        {"position": "-1.00"},
        {"position": 0.0},
        {"position": False},
        {"position_fp": "1e-50"},
        {"position_fp": "0.000"},
        {"position_fp": True},
        {"position_fp": "+0"},
        {"position_fp": " 0 "},
    ],
)
async def test_conflicting_or_malformed_position_never_means_flat(bad):
    c = reads(positions=[{"ticker": "M", "position_fp": "0.00", **bad}])
    with pytest.raises(ValueError):
        await _committed_cents(c, "M", 43)
    assert await _read_ticker_state(c, "M", Mock()) is None
    assert await holds_or_rests_opposite_side(empty_db(), c, "M", "YES")
    assert await c._held_on_side("M", "yes") is None
    assert (await close_position(c, "M", dry=True))["reason"] == "position_unreadable"
    c.place_order.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [
    {"market_exposure_dollars": "-1"},
    {"market_exposure_dollars": "1.00", "market_exposure": 2},
    {"market_exposure": False},
    {"market_exposure_dollars": "10.0001"},
])
async def test_identical_invalid_basis_does_not_verify_a_close(bad):
    c = reads(positions=[{"ticker": "M", "position_fp": "10.00", **bad}])
    result = await close_position(c, "M", dry=True)
    # The initial account scan now validates basis before choosing a side.
    assert result["reason"] == "position_unreadable" and "side" not in result
    c.get_positions.assert_awaited_once()
    c.get_orders.assert_not_awaited()
    c.get_market.assert_not_awaited()
    c.place_order.assert_not_awaited()


@pytest.mark.asyncio
async def test_duplicates_do_not_create_certainty_about_a_flat_position():
    c = reads(positions=[{"ticker": "M", "position_fp": "0.00"}] * 2)
    with pytest.raises(ValueError):
        await _committed_cents(c, "M", 43)
    assert await _read_ticker_state(c, "M", Mock()) is None
    assert await c._held_on_side("M", "yes") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    BAD_SCOPES
    + [
        {"book_side": "ask"},
        {"outcome_side": None, "book_side": "bid"},
        {"book_side": ""},
        {"book_side": {}},
        {"remaining_count": 4},
        {"remaining_count": True},
        {"remaining_count_fp": "0"},
        {"remaining_count_fp": "-0.05"},
        {"remaining_count_fp": "4e0"},
        {"initial_count_fp": "0.10"},
        {"initial_count_fp": "4", "fill_count_fp": "2.00"},
        {"remaining_count_fp": "3.02", "remaining_count": 3},
        {"fill_count_fp": "-1"},
        {"order_id": "coid:local"},
        {"order_id": "remote/page"},
        {"order_id": "order?status"},
        {"status": "canceled"},
        {"status": "executed"},
        {"status": None},
    ],
)
async def test_resting_conflicts_hold_buy_and_sell_even_when_order_looks_same_side(bad):
    c = reads(
        positions=[{"ticker": "M", "position_fp": "10.00"}],
        orders=[{"ticker": "M", "remaining_count_fp": "3.00", "outcome_side": "yes", **bad}],
    )
    with pytest.raises(ValueError):
        await _committed_cents(c, "M", 43)
    assert await _sellable_contracts(c, "M", "YES") is None
    assert await holds_or_rests_opposite_side(empty_db(), c, "M", "YES")
    assert (await close_position(c, "M", dry=True))["reason"] == "sellable_unreadable"
    c.place_order.assert_not_awaited()
    c.get_market.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        {"no_price_dollars": "0.30", "yes_price_dollars": "0.80"},
        {"no_price_dollars": "0.9", "no_price": 20},
        {"no_price_dollars": "2e-1"},
        {"yes_price_dollars": "1.30"},
        {"no_price_dollars": "0.00000001"},
        {"no_price_dollars": "0.0"},
        {"yes_price": False},
        {"no_price": "invalid"},
    ],
)
async def test_bad_or_contradictory_prices_never_discount_a_resting_commitment(bad):
    c = reads(orders=[dict(ticker="M", outcome_side="no", remaining_count_fp="3.00", **bad)])
    with pytest.raises(ValueError):
        await _committed_cents(c, "M", 34)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row",
    [
        {"market_exposure_dollars": "0.50", "market_exposure": 120},
        {"market_exposure_dollars": "5e-1"},
        {"market_exposure_dollars": " 0.50"},
        {"market_exposure_dollars": "0.0000001"},
        {"market_exposure_dollars": "0.50", "market_exposure": True},
    ],
)
async def test_bad_or_conflicting_basis_never_reduces_a_commitment(row):
    c = reads(positions=[dict(ticker="M", position_fp="2.00", **row)])
    with pytest.raises(ValueError):
        await _committed_cents(c, "M", 30)


@pytest.mark.asyncio
async def test_matching_aliases_economic_direction_and_fractional_reservations():
    c = reads(
        positions=[
            {
                "ticker": "M",
                "position_fp": "10.00",
                "position": 10,
                "market_exposure_dollars": "6.001",
                "market_exposure": 600,
            }
        ],
        orders=[
            {
                "ticker": "M",
                "order_id": "o1",
                "book_side": "ask",
                "outcome_side": "no",
                "remaining_count_fp": "3.00",
                "remaining_count": 3,
                "yes_price_dollars": "0.2500",
                "no_price_dollars": "0.7500",
                "initial_count_fp": "4.00",
                "fill_count_fp": "1.00",
                "status": "resting",
            },
            {"ticker": "M", "order_id": "o2", "book_side": "bid", "remaining_count_fp": "0.12"},
        ],
    )
    # Cost 600.1 cents plus a 225 cent sale-direction commitment, then
    # the full 12 cent value of the other order. Round up only at the end.
    assert await _committed_cents(c, "M", 30) == 838
    assert await _sellable_contracts(c, "M", "yes") == 7.0
    assert await c._held_on_side("M", "yes") == Decimal(10)
    assert await holds_or_rests_opposite_side(empty_db(), c, "M", "YES")
    c.place_order.assert_not_awaited()
