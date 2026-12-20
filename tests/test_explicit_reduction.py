"""No order can leave these in-memory client doubles."""
from decimal import Context, localcontext
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiClient, KalshiOrderBlocked
from kalshi_toolbox.risk.risk_governor import GovernorDecision
from tests.test_reduce_only_exit import LIMIT_HALT, TICKER, _gov, _halt, _pos

CLEAR = GovernorDecision(False, [], 10000, 10000, 10000)
ORDER = dict(ticker=TICKER, order_id="earlier", book_side="ask", remaining_count_fp="0.25")


def trader(position="2.75", orders=None):
    client = KalshiClient.__new__(KalshiClient)
    client.get_positions = AsyncMock(
        return_value={"cursor": "", "market_positions": _pos(position)}
    )
    client.get_orders = AsyncMock(return_value={"orders": orders or [], "cursor": ""})
    client._make_authenticated_request = AsyncMock(
        return_value={"order_id": "fictional", "fill_count": "0"}
    )
    return client


async def close(client, side="yes", **overrides):
    terms = dict(
        ticker=TICKER,
        client_order_id="new",
        side=side,
        action="sell",
        count=2.5,
        type_="limit",
        reduce_only=True,
        **{side + "_price": 43},
    )
    return await client.place_order(**dict(terms, **overrides))


@pytest.mark.parametrize("risk", [CLEAR, LIMIT_HALT])
@pytest.mark.parametrize(
    "side,position,book,price", [("yes", "2.75", "ask", "0.4300"), ("no", "-2.75", "bid", "0.5700")]
)
@pytest.mark.asyncio
async def test_exact_available_quantity_is_price_bounded_and_never_rests(
    risk, side, position, book, price
):
    client = trader(position, [dict(ORDER, book_side=book)])
    with _gov(risk), localcontext(Context(prec=1)):
        response = await close(client, side)
    assert response["reduce_only_ioc"] is True
    client._make_authenticated_request.assert_awaited_once()
    args = client._make_authenticated_request.await_args
    assert args.args[0] == "POST"
    sent = args.kwargs["json_data"]
    assert sent["reduce_only"] is True and sent["time_in_force"] == "immediate_or_cancel"
    assert sent["count"] == "2.50" and sent["side"] == book and sent["price"] == price
    assert sent["self_trade_prevention_type"] == "taker_at_cross"
    assert "expiration_time" not in sent and "dispatch_state" not in sent


@pytest.mark.parametrize(
    "changes",
    [
        {"action": "buy"},
        {"expiration_ts": 2000000000},
        {"reduce_only": "true"},
        {"reduce_only": 1},
        {"reduce_only": None},
        {"count": 2.501},
    ],
)
@pytest.mark.asyncio
async def test_bad_reduction_never_reaches_the_network(changes):
    client = trader()
    with _gov(CLEAR), pytest.raises(KalshiOrderBlocked):
        await close(client, **changes)
    client.get_orders.assert_not_awaited()
    client.get_positions.assert_not_awaited()
    client._make_authenticated_request.assert_not_awaited()


@pytest.mark.parametrize("risk", [CLEAR, LIMIT_HALT])
@pytest.mark.parametrize(
    "position,orders",
    [
        ("2.49", []),
        ("-3", []),
        ("0.00", []),
        ("2.75", [dict(ORDER, remaining_count_fp="0.26")]),
        ("2.75", [dict(ORDER, order_id="")]),
        ("2.75", [dict(ORDER, exchange_index=1)]),
        ("10", [ORDER, ORDER]),
        ("10", [dict(ORDER, outcome_side="yes")]),
        ("10", [dict(ORDER, yes_price_dollars="0.43", no_price_dollars="0.58")]),
    ],
)
@pytest.mark.asyncio
async def test_new_or_conflicting_commitment_vetoes_an_explicit_close(risk, position, orders):
    client = trader(position, orders)
    with _gov(risk), pytest.raises(KalshiOrderBlocked):
        await close(client)
    client._make_authenticated_request.assert_not_awaited()


@pytest.mark.asyncio
async def test_only_a_later_page_exposes_the_new_commitment():
    client = trader()
    client.get_orders.side_effect = [
        {"orders": [], "cursor": "next"},
        {"orders": [dict(ORDER, remaining_count_fp="0.26")], "cursor": ""},
    ]
    with _gov(CLEAR), pytest.raises(KalshiOrderBlocked):
        await close(client)
    assert client.get_orders.await_count == 2
    client._make_authenticated_request.assert_not_awaited()


@pytest.mark.asyncio
async def test_manual_stop_wins_even_with_enough_inventory():
    client = trader()
    with _gov(_halt("MANUAL_HALT: stop")), pytest.raises(KalshiOrderBlocked, match="MANUAL_HALT"):
        await close(client)
    client.get_positions.assert_not_awaited()
    client._make_authenticated_request.assert_not_awaited()


@pytest.mark.parametrize("side,position,book", [("yes", "2.75", "ask"), ("no", "-2.75", "bid")])
@pytest.mark.parametrize(
    "tail",
    [
        {"cursor": "", "orders": [dict(ORDER, remaining_count_fp="0.26")]},
        {"orders": []},
        {"orders": [], "cursor": None},
        {"orders": [], "cursor": "more"},
        {"orders": [], "cursor": "", "error": "unknown"},
        {"orders": [dict(ORDER, order_id=None)], "cursor": ""},
        {"orders": [ORDER, ORDER], "cursor": ""},
        {"orders": [dict(ORDER, remaining_count_fp="0.251")], "cursor": ""},
        OSError("hidden"),
    ],
)
async def test_implicit_reduction_during_halt_checks_every_resting_page(side, position, book, tail):
    client = trader(position)
    if isinstance(tail, dict):
        tail = {**tail, "orders": [dict(order, book_side=book) for order in tail["orders"]]}
    client.get_orders.side_effect = [{"cursor": "more", "orders": []}, tail]
    with _gov(LIMIT_HALT), pytest.raises(KalshiOrderBlocked, match="RISK_HALT"):
        await close(client, side, reduce_only=False)
    assert client.get_orders.await_count == 2
    client._make_authenticated_request.assert_not_awaited()


@pytest.mark.parametrize("side,position,book", [("yes", "2.75", "ask"), ("no", "-2.75", "bid")])
async def test_implicit_halt_exit_with_exact_net_holding_remains_exchange_capped(
    side, position, book
):
    client = trader(position, [dict(ORDER, book_side=book)])
    with _gov(LIMIT_HALT):
        response = await close(client, side, reduce_only=False)
    client.get_orders.assert_awaited_once_with(ticker=TICKER, status="resting")
    client.get_positions.assert_awaited_once()
    assert response["reduce_only_ioc"] is True
    client._make_authenticated_request.assert_awaited_once()
    data = client._make_authenticated_request.await_args.kwargs["json_data"]
    assert data["time_in_force"] == "immediate_or_cancel" and data["reduce_only"] is True
