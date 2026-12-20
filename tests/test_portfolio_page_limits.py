"""Page and partition boundaries for fictional portfolio evidence."""

from contextlib import aclosing
from copy import deepcopy
from unittest.mock import AsyncMock, Mock, call

import pytest

from kalshi_toolbox.agent.pending import resolve_pending
from kalshi_toolbox.jobs.exit_review import PrimaryHistory
from kalshi_toolbox.utils.pagination import PaginationError, fetch_all_pages, iter_pages
from tests.test_request_terms import order, request


@pytest.mark.parametrize("source", ["get_orders", "get_historical_orders"])
async def test_late_overflow_cannot_confirm_an_earlier_match(source):
    client = Mock()
    client.get_orders = AsyncMock(return_value={"orders": [order()], "cursor": ""})
    client.get_historical_orders = AsyncMock(return_value={"orders": [], "cursor": ""})

    async def history(*, ticker, limit, cursor):
        if cursor is None:
            return {"orders": [order()], "cursor": "more"}
        return {
            "orders": [{"order_id": f"other-{n}"} for n in range(limit + 1)],
            "cursor": "",
        }

    setattr(client, source, history)
    journal = [request()]
    before = deepcopy(journal)
    assert await resolve_pending(journal, client) == (before, [])
    assert journal == before


@pytest.mark.parametrize("field", ["orders", "fills", "settlements", "event_positions"])
async def test_refuse_a_long_page_before_any_row_is_visible(field):
    fetch = AsyncMock(return_value={field: [{}, {}, {}], "cursor": "private-marker"})
    async with aclosing(iter_pages(fetch, field, page_size=2)) as pages:
        with pytest.raises(PaginationError) as error:
            await anext(pages)
    fetch.assert_awaited_once_with(limit=2, cursor=None)
    assert "private-marker" not in str(error.value)


async def test_positions_count_events_and_include_all_their_markets():
    positions = [{"ticker": f"CASE-{n}"} for n in range(4)]
    event = {"event_ticker": "CASE"}
    first = {"market_positions": positions, "event_positions": [event], "cursor": "more"}
    end = {"market_positions": [], "event_positions": [], "cursor": ""}
    fetch = AsyncMock(side_effect=[first, end])
    assert await fetch_all_pages(fetch, "market_positions", page_size=1) == positions
    assert fetch.await_args_list == [call(limit=1, cursor=None), call(limit=1, cursor="more")]
    # Legacy adapters can omit the event totals. Counting markets would reject
    # a legitimate page containing several markets from one event.
    old = AsyncMock(return_value={"market_positions": positions, "cursor": ""})
    assert await fetch_all_pages(old, "market_positions", page_size=1) == positions
    excess = dict(first, event_positions=[event, {"event_ticker": "OTHER"}], cursor="")
    with pytest.raises(PaginationError):
        await fetch_all_pages(AsyncMock(return_value=excess), "market_positions", page_size=1)


@pytest.mark.parametrize("totals", [None, False, {}, "private-marker"])
async def test_invalid_event_list_is_not_the_same_as_omitted_totals(totals):
    fetch = AsyncMock(
        return_value={"market_positions": [], "event_positions": totals, "cursor": ""}
    )
    with pytest.raises(PaginationError) as error:
        await fetch_all_pages(fetch, "market_positions")
    assert "private-marker" not in str(error.value)


@pytest.mark.parametrize("budget", [True, False, 0, -1, 1.5, "2", 1001])
async def test_invalid_portfolio_page_sizes_make_no_request(budget):
    fetch = AsyncMock(return_value={"orders": [], "cursor": ""})
    with pytest.raises(PaginationError):
        await fetch_all_pages(fetch, "orders", page_size=budget)
    fetch.assert_not_awaited()


async def test_unset_page_size_retains_the_adapters_call_signature():
    fetch = AsyncMock(return_value={"orders": [{}] * 100, "cursor": ""})
    assert len(await fetch_all_pages(fetch, "orders", page_size=None)) == 100
    fetch.assert_awaited_once_with()
    too_many = AsyncMock(return_value={"orders": [{}] * 101, "cursor": ""})
    with pytest.raises(PaginationError):
        await fetch_all_pages(too_many, "orders", page_size=None)
    too_many.assert_awaited_once_with()
    explicit = AsyncMock(return_value={"orders": [{}] * 101, "cursor": ""})
    assert len(await fetch_all_pages(explicit, "orders", page_size=None, limit=101)) == 101
    explicit.assert_awaited_once_with(limit=101)


async def test_reused_response_cannot_rewrite_previous_working_orders():
    row = {"order_id": "first", "details": {"count_fp": "10.00"}}
    first = deepcopy(row)

    async def fetch(*, limit, cursor):
        if cursor:
            row.update(order_id="second")
            row["details"]["count_fp"] = "0.01"
        return {"orders": [row], "cursor": "" if cursor else "next"}

    rows = await fetch_all_pages(fetch, "orders", page_size=1)
    second = deepcopy(row)
    row.clear()
    assert rows == [first, second]


@pytest.mark.parametrize("source", ["get_orders", "get_historical_orders"])
@pytest.mark.parametrize(
    "scope",
    [
        {"subaccount": 1},
        {"subaccount": None},
        {"subaccount": False},
        {"subaccount_number": 2},
        {"exchange_index": 1},
    ],
)
async def test_primary_history_refuses_a_different_request_scope_before_reading(source, scope):
    client = Mock()
    client._make_authenticated_request = AsyncMock(return_value={"orders": [], "cursor": ""})
    with pytest.raises(ValueError):
        await getattr(PrimaryHistory(client), source)(ticker="CASE", **scope)
    client._make_authenticated_request.assert_not_awaited()


async def test_primary_history_keeps_the_filter_on_each_page():
    client = Mock()
    client._make_authenticated_request = AsyncMock(
        side_effect=[{"orders": [], "cursor": "second"}, {"orders": [], "cursor": ""}]
    )
    assert await fetch_all_pages(PrimaryHistory(client).get_orders, "orders", ticker="CASE") == []
    params = {"ticker": "CASE", "subaccount": 0, "limit": 200}
    assert client._make_authenticated_request.await_args_list == [
        call("GET", "/trade-api/v2/portfolio/orders", params=params),
        call("GET", "/trade-api/v2/portfolio/orders", params={**params, "cursor": "second"}),
    ]
