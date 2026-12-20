"""A partial list cannot prove zero commitments or unique order identity."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.utils.balances import checked_portfolio_cents
from kalshi_toolbox.utils.order_evidence import find_order_by_request
from kalshi_toolbox.utils.pagination import PaginationError, fetch_all_pages
from tests.market_fixtures import active_market
from tests.test_guarded_market import fake, request as guarded_request

EVIDENCE_LISTS = ["orders", "market_positions", "event_positions", "fills", "settlements", "markets"]
BAD_ENDS = [
    {},
    {"cursor": None},
    {"cursor": False},
    {"cursor": 0},
    {"cursor": []},
    {"cursor": " "},
    {"cursor": " next"},
    {"cursor": "next\npage"},
    {"cursor": "", "error": "PRIVATE-DETAIL"},
    {"cursor": "", "error": None},
    {"cursor": "", "status_code": 206},
    {"cursor": "next", "status_code": 500},
    {"cursor": "", "status_code": "200"},
    {"cursor": "", "status_code": 200.0},
    {"cursor": "", "status_code": True},
    {"cursor": "", "empty_body": True},
    {"cursor": "", "empty_body": 0},
    {"cursor": "", "success": False},
    {"cursor": "", "success": 1},
    {"cursor": "", "success": None},
]


@pytest.mark.parametrize("key", EVIDENCE_LISTS)
@pytest.mark.parametrize("last", BAD_ENDS)
async def test_no_partial_list_on_bad_end_marker(key, last):
    read = AsyncMock(side_effect=[{key: [{"value": 1}], "cursor": "opaque+/="}, {key: [], **last}])
    with pytest.raises(PaginationError) as exc:
        await fetch_all_pages(read, key, max_pages=3, ticker="DEMO")
    assert "PRIVATE-DETAIL" not in str(exc.value)
    assert read.await_count == 2
    assert read.await_args.kwargs == dict(ticker="DEMO", cursor="opaque+/=", limit=200)


@pytest.mark.parametrize("key", EVIDENCE_LISTS)
async def test_empty_nonterminal_page_does_not_hide_later_evidence(key):
    metadata = {"status_code": 200, "success": True, "empty_body": False}
    read = AsyncMock(
        side_effect=[{key: [], "cursor": "next", **metadata}, {key: [{"row": 2}], "cursor": ""}]
    )
    assert await fetch_all_pages(read, key, max_pages=2) == [{"row": 2}]


@pytest.mark.parametrize("key", EVIDENCE_LISTS)
async def test_opaque_cursor_keeps_its_case_and_symbols_and_cannot_repeat(key):
    page = {key: [], "cursor": "k9_Ab-+/="}
    read = AsyncMock(return_value=page)
    with pytest.raises(PaginationError, match="repeated"):
        await fetch_all_pages(read, key)
    assert read.await_count == 2
    assert read.await_args.kwargs["cursor"] == page["cursor"]


@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize("read", ["get_positions", "get_orders"])
@pytest.mark.parametrize(
    "bad",
    [{}, {"cursor": None}, {"error": "PRIVATE-DETAIL", "cursor": ""}, {"success": False, "cursor": ""}],
)
@pytest.mark.parametrize("preview", [True, False])
async def test_guards_require_a_complete_inventory_and_order_list(
    tmp_path, action, read, bad, preview
):
    client = fake({"market": active_market(yes_bid=48, yes_ask=50, no_bid=50, no_ask=52)})
    adapter = getattr(client, read)
    key = "orders" if read == "get_orders" else "market_positions"
    adapter.side_effect = [{**adapter.return_value, "cursor": "next"}, {key: [], **bad}]
    result = await guarded_request(client, tmp_path, action, price=None, dry=preview)
    assert adapter.await_count == 2
    assert not result["ok"] and "PRIVATE-DETAIL" not in str(result)
    client.place_order.assert_not_awaited()
    assert not (tmp_path / "decisions.jsonl").exists()


@pytest.mark.parametrize("archive", [False, True])
@pytest.mark.parametrize("bad", [{}, {"cursor": None}, {"cursor": "", "error": "private"}])
async def test_a_request_match_is_never_unique_on_unfinished_history(archive, bad):
    complete = {"orders": [], "cursor": ""}
    replies = [
        {"orders": [{"client_order_id": "req", "order_id": "order"}], "cursor": "next"},
        {"orders": [], **bad},
    ]
    client = SimpleNamespace(
        get_orders=AsyncMock(side_effect=[complete] if archive else replies),
        get_historical_orders=AsyncMock(side_effect=replies if archive else [complete]),
    )
    with pytest.raises(PaginationError):
        await find_order_by_request("req", "DEMO", client)


@pytest.mark.parametrize("bad", [{}, {"cursor": None}, {"cursor": "", "error": "private"}])
async def test_balance_projection_does_not_discard_bad_page_evidence(bad):
    client = SimpleNamespace(
        get_balance=AsyncMock(return_value={"balance": 10000, "portfolio_value": 0}),
        get_positions=AsyncMock(return_value={"market_positions": [], **bad}),
    )
    with pytest.raises((PaginationError, ValueError)):
        await checked_portfolio_cents(client)
