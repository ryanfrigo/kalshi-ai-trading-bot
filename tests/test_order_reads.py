"""Only successful GET evidence should change a saved order."""

from copy import deepcopy
from unittest.mock import AsyncMock, Mock

import pytest

from kalshi_toolbox.agent.pending import resolve_pending
from kalshi_toolbox.clients.kalshi_client import KalshiAPIError, KalshiClient
from kalshi_toolbox.jobs.exit_review import read_exit_order
from kalshi_toolbox.utils.order_evidence import find_order_by_request
from tests.test_request_terms import both_must_hold, order, request

FAILED = (
    {"status_code": 206},
    {"status_code": 404},
    {"status_code": "200"},
    {"status_code": True},
    {"empty_body": True},
    {"empty_body": 0},
    {"success": False},
    {"success": 1},
    {"error": {"message": "fictional response text"}},
    {"error": None},
)
OK = dict(status_code=200, success=True, empty_body=False)


@pytest.mark.parametrize("metadata", FAILED)
def test_invalid_row_never_resolves_even_a_previously_acknowledged_order(metadata):
    both_must_hold(request(), order(**metadata))


@pytest.mark.parametrize("archived", [False, True])
@pytest.mark.parametrize("metadata", FAILED)
async def test_failed_nested_record_in_either_history_stays_pending(archived, metadata):
    payload = order(**metadata)
    client = Mock()
    client.get_orders = AsyncMock(
        return_value={"orders": [] if archived else [payload], "cursor": ""}
    )
    client.get_historical_orders = AsyncMock(
        return_value={"orders": [payload] if archived else [], "cursor": ""}
    )
    rows = [request()]
    assert await resolve_pending(rows, client) == (rows, [])


def read_client(reply):
    client = KalshiClient.__new__(KalshiClient)
    client._make_authenticated_request = AsyncMock(return_value=reply)
    return client


async def assert_detail_held(payload):
    before = deepcopy(payload)
    client = read_client(payload)
    with pytest.raises(KalshiAPIError) as caught:
        await client.get_order("order")
    assert caught.value.status_code is None
    assert "fictional response text" not in str(caught.value)
    client._make_authenticated_request.assert_awaited_once_with(
        "GET", "/trade-api/v2/portfolio/orders/order"
    )

    adapter = Mock()
    adapter.get_order = AsyncMock(return_value=payload)
    adapter.get_historical_orders = AsyncMock()
    with pytest.raises(ValueError) as exc:
        await read_exit_order("order", "CASE", adapter)
    assert "fictional response text" not in str(exc.value)
    adapter.get_historical_orders.assert_not_awaited()
    assert before == payload


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "metadata", FAILED + ({"exchange_index": 1}, {"subaccount_number": True}, {"subaccount": 2})
)
async def test_get_rejects_incomplete_evidence_without_falling_back_to_history(nested, metadata):
    payload = {"order": order()}
    (payload["order"] if nested else payload).update(metadata)
    await assert_detail_held(payload)


@pytest.mark.parametrize(
    "outer",
    [
        {"order_id": "wrong"},
        {"client_order_id": "wrong"},
        {"ticker": "wrong"},
        {"market_ticker": "wrong"},
        {"status": "resting"},
        {"fill_count_fp": "1.26"},
        {"remaining_count_fp": "1.00"},
        {"initial_count_fp": "8.00"},
        {"book_side": "bid"},
        {"time_in_force": "immediate_or_cancel"},
        {"reduce_only": 0},
        {"no_price_dollars": "0.61"},
        {"yes_price_dollars": "0.45"},
        {"taker_fees_dollars": "0.45"},
        {"taker_fill_cost_dollars": "0.5000"},
        {"expiration_time": False},
    ],
)
async def test_conflicting_outer_order_terms_cannot_override_the_body(outer):
    await assert_detail_held(
        {"order": order(reduce_only=False, taker_fees_dollars="0.01"), **outer}
    )


@pytest.mark.parametrize(
    "payload", [None, [], {}, {"order": None}, {"order": []}, {"order": order(order_id="other")}]
)
async def test_requested_order_must_exist_in_the_response(payload):
    await assert_detail_held(payload)


async def test_checked_reply_retains_additional_metadata():
    row = order(**OK)
    response = {
        "order": row,
        "ticker": "CASE",
        "reduce_only": False,
        "unknown_field": "v",
        "exchange_index": 0,
        **OK,
    }
    row["reduce_only"] = False
    before = deepcopy(response)
    assert await read_client(response).get_order("order") == before
    assert await read_exit_order("order", "CASE", read_client(response)) == before
    assert response == before


async def test_history_keeps_original_copy_while_reading_archive():
    first = order()
    before = deepcopy(first)
    client = Mock()
    client.get_orders = AsyncMock(return_value={"orders": [first], "cursor": ""})

    async def archive(**kwargs):
        first["client_order_id"] = "changed"
        return {"orders": [], "cursor": ""}

    client.get_historical_orders = archive
    assert await find_order_by_request("request", "CASE", client) == before


@pytest.mark.parametrize("issue", ["changed_copy", "failed_row", "wrong_partition"])
async def test_explicit_http_404_does_not_vouch_for_the_archived_copy(issue):
    client = Mock()
    client.get_order = AsyncMock(side_effect=KalshiAPIError("missing", status_code=404))
    row = order(reduce_only=False)
    rows = {
        "changed_copy": [row, dict(row, reduce_only=0)],
        "failed_row": [dict(row, success=False)],
        "wrong_partition": [dict(row, subaccount_number=2)],
    }
    client.get_historical_orders = AsyncMock(return_value={"orders": rows[issue], "cursor": ""})
    with pytest.raises((ValueError, LookupError)):
        await read_exit_order("order", "CASE", client)
    client.get_historical_orders.assert_awaited_once()
