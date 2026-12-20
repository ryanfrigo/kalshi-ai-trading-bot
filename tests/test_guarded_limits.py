"""Order-price intent and ticker matching on a local, recording exchange."""

import httpx
import pytest

from kalshi_toolbox import mcp_server as server
from kalshi_toolbox.agent.toolbelt import resolve_sell
from tests import test_mcp_mutating as exchange

ex = exchange.ex


async def _submit(ex, tool, **terms):
    if tool == "trade":
        return await server.trade(ticker="T-A", side="yes", count=1, confirm=True, **terms)
    ex.positions["T-A"] = "2.50"
    return await server.close(ticker="T-A", count=1, confirm=True, **terms)


@pytest.mark.parametrize("tool", ["trade", "close"])
@pytest.mark.parametrize("price", [
    0.006, 0.5001, 0.505, 0.509, 0.994, 5.0, float("inf"), float("nan"), 10**400,
])
async def test_never_round_or_clip_a_limit(ex, tool, price):
    result = await _submit(ex, tool, price=price)
    assert result["ok"] is False and "price" in result["reason"]
    assert not ex.log and not exchange._journal_lines()


@pytest.mark.parametrize("tool", ["trade", "close"])
@pytest.mark.parametrize("change", [
    {"ticker": "T-B"}, {"ticker": None}, {"status": "settled"}, {"error": "bad"},
    {"status": "closed"}, {"success": False}, {"yes_bid": 40}, {"no_bid_dollars": 0.70},
])
async def test_invalid_market_blocks_a_manual_limit(ex, tool, change):
    ex.markets["T-A"].update(change)
    assert (await _submit(ex, tool, price=0.49))["ok"] is False
    assert not ex.posts and not exchange._journal_lines()


@pytest.mark.parametrize("change", [
    {"yes_ask": 30}, {"yes_ask_size_fp": "0.50"}, {"yes_ask_dollars": "0.5075"}, {"yes_ask_dollars": True},
    {"yes_ask_dollars": "null"}, {"yes_ask_dollars": "0.3900"},
    {"yes_ask_dollars": "0.4500", "yes_bid_dollars": "0.4000"},
])
async def test_do_not_cross_invalid_asks(ex, change):
    ex.markets["T-A"].update(change)
    assert (await _submit(ex, "trade"))["ok"] is False
    assert not ex.posts


@pytest.mark.parametrize("price", ["0.4875", "NaN", "inf", True, "?", 0.50 + 0.001])
async def test_sell_never_rounds_an_invalid_market_bid(ex, price):
    ex.markets["T-A"]["yes_bid_dollars"] = price
    assert (await _submit(ex, "close"))["ok"] is False
    assert not ex.posts


@pytest.mark.parametrize("patch", [
    {"cursor": "more"}, {"cursor": None}, {"error": "unreadable"},
    {"market_positions": [{"ticker": "T-A", "position_fp": "3.00", "position": -3}]},
    {"market_positions": [{"ticker": "T-A", "position_fp": "3.00"}] * 2},
    {"market_positions": [{"ticker": "T-A", "position_fp": "3.00"}, {"ticker": "T-B"}]},
    {"market_positions": [{"ticker": "T-A", "position_fp": "3.009"}]},
    {"market_positions": [{"ticker": "T-A", "position_fp": True}]},
])
async def test_first_inventory_read_must_be_complete_and_unambiguous(ex, monkeypatch, patch):
    real = ex.handle
    reads = []

    def handle(request):
        response = real(request)
        if request.url.path.endswith("/positions") and not reads:
            reads.append(True)
            return httpx.Response(200, json={**response.json(), **patch})
        return response

    monkeypatch.setattr(ex, "handle", handle)
    assert (await _submit(ex, "close"))["ok"] is False
    assert reads and not ex.posts


@pytest.mark.parametrize("quantity", [0.50, -0.99, "0.51", "-0.98"])
def test_no_whole_lot_available(quantity):
    assert resolve_sell(quantity) == (None, 0)


@pytest.mark.parametrize("bad", [None, False, True, "0.001", -0.00001, "?", float("nan")])
def test_malformed_holding_is_not_sellable(bad):
    assert resolve_sell(bad) == (None, 0)


def test_a_close_uses_whole_lots_and_preserves_the_held_side():
    assert resolve_sell("-1.99") == ("no", 1)
    assert resolve_sell("21.99", 22) == ("yes", 21)
    assert resolve_sell("3.99", True) == (None, 0)


@pytest.mark.parametrize("price", [0.01, 0.07, 0.29, 0.57, 0.99])
@pytest.mark.parametrize("tool", ["trade", "close"])
async def test_preserve_exact_cent_limits_even_with_small_displayed_size(ex, tool, price):
    ex.markets["T-A"]["yes_ask_size_fp"] = "0.25"
    result = await _submit(ex, tool, price=price)
    assert result["ok"] and ex.posts[0]["price"] == f"{price:.4f}"


async def test_an_unavailable_opposite_ask_does_not_change_a_valid_limit(ex):
    ex.markets["T-A"].update(no_ask_dollars="1.0000", yes_bid_dollars="0.0000")
    result = await _submit(ex, "trade", price=0.43)
    assert result["ok"] and ex.posts[0]["price"] == "0.4300"
