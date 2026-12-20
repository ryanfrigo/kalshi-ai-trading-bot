"""A single ticker read can block execution. It must never invent free contracts."""

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.jobs.execute import (
    _read_ticker_state,
    _sellable_contracts,
    place_sell_limit_order,
)
from kalshi_toolbox.utils.database import DatabaseManager, Position

TICKER = "SIM-A"
HELD = {"ticker": TICKER, "position_fp": "4.50"}
RESTING = {"ticker": TICKER, "outcome_side": "no", "remaining_count_fp": "1.00"}


def fake(*, positions=None, orders=None):
    client = object.__new__(KalshiClient)
    client.get_positions = AsyncMock(return_value=positions)
    client.get_orders = AsyncMock(return_value=orders)
    client.place_order = AsyncMock(side_effect=AssertionError("unexpected trade"))
    client.cancel_order = AsyncMock(side_effect=AssertionError("unexpected cancel"))
    return client


def page(rows, key="orders", **kwargs):
    return {key: rows, "cursor": "", **kwargs}


@pytest.mark.parametrize(
    "data",
    [
        {"market_positions": [HELD]},
        page([HELD], "market_positions", cursor="next"),
        page([HELD], "market_positions", cursor=False),
        page([HELD], "market_positions", error="bad"),
        page([HELD], "market_positions", success=False),
        page([HELD, HELD], "market_positions"),
        page([HELD, {}], "market_positions"),
        *[
            page([{**HELD, "position_fp": x}], "market_positions")
            for x in (True, 4, "1e-99", "1.001", "+4", None, "")
        ],
        page([{"ticker": TICKER}], "market_positions"),
        page([{**HELD, "position": -4}], "market_positions"),
    ],
)
async def test_ambiguous_position_never_establishes_flat_or_sellable(data):
    client = fake(positions=data, orders=page([]))
    assert await client._held_on_side(TICKER, "YES") is None
    assert await _read_ticker_state(client, TICKER, MagicMock()) is None
    client.place_order.assert_not_awaited()
    client.cancel_order.assert_not_awaited()


@pytest.mark.parametrize(
    "data",
    [
        {"orders": []},
        page([], cursor=None),
        page([], cursor="next"),
        page([RESTING], cursor="next"),
        page([RESTING], errors=[]),
        page([], status_code=429),
        page([], success=1),
        page([None]),
        page([{}]),
        page([dict(RESTING, error="bad")]),
    ],
)
async def test_ambiguous_order_page_blocks_flat_cleanup_and_sellable(data):
    client = fake(positions=page([HELD], "market_positions"), orders=data)
    assert await _sellable_contracts(client, TICKER, "YES") is None
    assert await _read_ticker_state(client, TICKER, MagicMock()) is None


@pytest.mark.parametrize(
    "override",
    [
        {"remaining_count_fp": True},
        {"remaining_count_fp": "1.009"},
        {"remaining_count_fp": "1e-200"},
        {"remaining_count_fp": " "},
        {"remaining_count": 0},
        {"remaining_count_fp": "bad", "remaining_count": 0},
        {"book_side": "bid"},
        {"action": "buy", "side": "yes"},
        {"status": "executed"},
    ],
)
async def test_contradictory_or_malformed_resting_order_is_never_netted(override):
    client = fake(
        positions=page([HELD], "market_positions"), orders=page([{**RESTING, **override}])
    )
    assert await _sellable_contracts(client, TICKER, "YES") is None


async def test_centicontract_subtraction_keeps_the_last_hundredth():
    orders = [dict(RESTING, remaining_count_fp="0.10"), dict(RESTING, remaining_count_fp="0.20")]
    held = dict(HELD, position_fp="0.31")
    client = fake(positions=page([held], "market_positions"), orders=page(orders))
    assert await _sellable_contracts(client, TICKER, "YES") == 0.01
    assert await _read_ticker_state(client, TICKER, MagicMock()) == (0.31, 2, 0.3)


@pytest.mark.parametrize("amount", ["0.01", "0.29", "0.57", "2.30", "4.00"])
async def test_fraction_preserved_through_the_actual_order_builder(tmp_path, amount):
    db = DatabaseManager(str(tmp_path / "fixture.sqlite"))
    await db.initialize()
    position = Position(TICKER, "YES", 0.35, 5, datetime.now(), live=True)
    position.id = await db.add_position(position)
    held = dict(HELD, position_fp=amount)
    client = fake(positions=page([held], "market_positions"), orders=page([]))

    def acknowledge(**kwargs):
        return {
            "order": {
                "order_id": "fictional-sale",
                "client_order_id": kwargs["client_order_id"],
                "ticker": TICKER,
                "fill_count": "0.00",
                "remaining_count": amount,
            }
        }

    client.place_order = AsyncMock(side_effect=acknowledge)
    assert await place_sell_limit_order(position, 0.40, db, client, live=True)
    assert client.place_order.await_args.kwargs["count"] == float(amount)
    client.cancel_order.assert_not_awaited()
