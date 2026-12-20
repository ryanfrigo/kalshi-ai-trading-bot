"""A plausible price is insufficient if the adapter reports a partial reply."""

from unittest.mock import AsyncMock, patch

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.utils.market_quote import (
    active_quote,
    fetch_entry_ask,
    fetch_exit_bid,
    market_row,
)
from kalshi_toolbox.utils.orderbook import read_book
from tests import test_mcp_mutating as fixture
from tests.market_fixtures import active_market, bid_book
from tests.test_dispatch_window import submit

ex = fixture.ex
BAD = [
    {"status_code": 206},
    {"status_code": 500},
    {"status_code": 200.0},
    {"status_code": None},
    {"empty_body": True},
    {"empty_body": 0},
    {"success": False},
    {"success": 1},
    {"error": None},
    {"error": "private marker"},
]


def replies(part, change):
    market = active_market("T-A")
    payload, book = {"market": market}, bid_book(market)
    target = {
        "envelope": payload,
        "market": market,
        "book": book,
        "bids": book["orderbook_fp"],
    }
    target[part].update(change)
    return payload, book


@pytest.mark.parametrize("part", ["envelope", "market", "book", "bids"])
@pytest.mark.parametrize("change", BAD)
def test_reject_partial_reads_at_either_layer(part, change):
    data, book = replies(part, change)
    with pytest.raises(ValueError) as exc:
        if part in ("envelope", "market"):
            market_row(data, "T-A")
        else:
            read_book(book, ticker="T-A")
    assert "private marker" not in str(exc.value)
    if part == "market":
        with pytest.raises(ValueError):
            active_quote(data["market"], "T-A")


@pytest.mark.parametrize("fetch", [fetch_entry_ask, fetch_exit_bid])
@pytest.mark.parametrize("side", ["yes", "no"])
@pytest.mark.parametrize("part", ["envelope", "market", "book", "bids"])
@pytest.mark.parametrize("incomplete", [True, False])
async def test_a_matching_price_and_quantity_cannot_override_read_status(
    fetch, side, part, incomplete
):
    change = {"success": True, "empty_body": False, "status_code": 206 if incomplete else 200}
    data, book = replies(part, change)
    client = AsyncMock()
    client.get_market.return_value = data
    client.get_orderbook.return_value = book
    if incomplete:
        with pytest.raises(ValueError):
            await fetch(client, "T-A", side)
        if part in ("market", "envelope"):
            client.get_orderbook.assert_not_awaited()
    else:
        result = await fetch(client, "T-A", side)
        assert result.cents > 0 and result.size > 0
        client.get_orderbook.assert_awaited_once()


@pytest.mark.parametrize("action", ["trade", "close"])
@pytest.mark.parametrize("part", ["envelope", "market"])
@pytest.mark.parametrize("change", BAD)
async def test_failed_quote_cannot_reserve_or_submit_an_order(ex, action, part, change):
    ex.positions["T-A"] = "5.00"
    data, _ = replies(part, change)
    with patch.object(KalshiClient, "get_market", AsyncMock(return_value=data)):
        answer = await submit(action)
    assert not answer["ok"] and answer["reason"] == "market_not_tradeable"
    assert ex.gets_only() and not ex.posts
    assert not fixture._journal_lines()
