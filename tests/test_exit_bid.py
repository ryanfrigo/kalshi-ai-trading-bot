"""An exit review needs a matching, still-current binary quote and displayed bid."""

from copy import deepcopy
from decimal import Decimal, Inexact, localcontext
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.utils.market_quote import MarketQuote, fetch_exit_bid
from tests.market_fixtures import active_market


BOOK = {
    "orderbook_fp": {
        "yes_dollars": [["0.48", "12.50"]],
        "no_dollars": [["0.50", "20.25"]],
    }
}


def market(**changes):
    return AsyncMock(
        get_market=AsyncMock(return_value={"market": active_market("T-A", **changes)}),
        get_orderbook=AsyncMock(return_value=deepcopy(BOOK)),
    )


@pytest.mark.parametrize("side,cents,quantity", [("yes", 48, "12.50"), ("no", 50, "20.25")])
async def test_both_sides_use_the_exact_bid_and_displayed_count(side, cents, quantity):
    client = market()
    with localcontext() as context:
        context.prec = 1
        context.traps[Inexact] = True
        bid = await fetch_exit_bid(client, "T-A", side)
    assert bid.cents == cents and bid.size == Decimal(quantity)
    assert isinstance(bid.quote, MarketQuote) and bid.quote.ticker == "T-A"
    client.get_market.assert_awaited_once_with("T-A")
    client.get_orderbook.assert_awaited_once_with("T-A", depth=1)


@pytest.mark.parametrize(
    "side,level",
    [
        ("yes", ["0.47", "12.50"]),
        ("no", ["0.49", "20.25"]),
        ("yes", ["0.48", "12.51"]),
        ("no", ["0.50", "2.25"]),
        ("yes", ["0.48", "0"]),
        ("no", ["0.50", "0.001"]),
    ],
)
async def test_changed_market_fails_closed(side, level):
    client = market()
    client.get_orderbook.return_value["orderbook_fp"][side + "_dollars"] = [level]
    with pytest.raises(ValueError):
        await fetch_exit_bid(client, "T-A", side)


@pytest.mark.parametrize(
    "changed",
    [
        {"orderbook": {}},
        {"ticker": "T-B"},
        {"market_ticker": "T-B"},
        {"error": {}},
        {"orderbook_fp": dict(BOOK["orderbook_fp"], error=True)},
        {"orderbook_fp": dict(BOOK["orderbook_fp"], ticker="T-B")},
    ],
)
async def test_ambiguous_depth_or_identity_is_refused(changed):
    client = market()
    client.get_orderbook.return_value.update(changed)
    with pytest.raises(ValueError):
        await fetch_exit_bid(client, "T-A", "yes")


@pytest.mark.parametrize(
    "changed",
    [
        {"bid": "0.4899"},
        {"status": "closed"},
        {"yes_bid_size_fp": "0"},
        {"quote_time": "1999-01-01T00:00:00Z"},
    ],
)
async def test_ineligible_touch_never_uses_a_lower_fallback(changed):
    client = market(**changed)
    with pytest.raises(ValueError):
        await fetch_exit_bid(client, "T-A", "yes")
    client.get_orderbook.assert_not_called()


async def test_quote_expires_while_depth_is_loading(monkeypatch):
    client = market()

    async def slow(*a, **kw):
        monkeypatch.setattr(MarketQuote, "current", lambda self: False)
        return BOOK

    client.get_orderbook.side_effect = slow
    with pytest.raises(ValueError):
        await fetch_exit_bid(client, "T-A", "yes")


@pytest.mark.parametrize("ticker,side", [("T/child", "yes"), ("T?x", "no"), ("T", "bid")])
async def test_bad_market_path_or_side_cannot_trigger_reads(ticker, side):
    client = market()
    with pytest.raises(ValueError):
        await fetch_exit_bid(client, ticker, side)
    client.get_market.assert_not_called()
    client.get_orderbook.assert_not_called()


@pytest.mark.parametrize(
    "side,cents,size",
    [("yes", 56, "20.25"), ("no", 52, "12.50")],
)
async def test_entry_asks_use_the_opposite_bid_and_quantity(side, cents, size):
    from kalshi_toolbox.utils.market_quote import fetch_entry_ask

    client = market(ask="0.5600")
    client.get_orderbook.return_value["orderbook_fp"]["no_dollars"] = [["0.44", "20.25"]]
    with localcontext() as context:
        context.prec = 1
        context.traps[Inexact] = True
        ask = await fetch_entry_ask(client, "T-A", side)
    assert (ask.cents, ask.size) == (cents, Decimal(size))
    client.get_orderbook.assert_awaited_once_with("T-A", depth=1)


@pytest.mark.parametrize("side", ["yes", "no", "invalid"])
async def test_an_inconsistent_or_unknown_entry_side_cannot_use_the_book(side):
    from kalshi_toolbox.utils.market_quote import fetch_entry_ask

    client = market()
    client.get_orderbook.return_value["orderbook_fp"] = {"yes_dollars": [], "no_dollars": []}
    with pytest.raises(ValueError):
        await fetch_entry_ask(client, "T-A", side)
    if side == "invalid":
        client.get_market.assert_not_called()
