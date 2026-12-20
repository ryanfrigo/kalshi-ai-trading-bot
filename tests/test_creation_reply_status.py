"""Conflicting creation evidence is never a reason to submit again."""

from decimal import Decimal

import httpx
import pytest

from kalshi_toolbox.clients import kalshi_client as kc
from kalshi_toolbox.utils.entry_receipts import entry_receipt
from kalshi_toolbox.utils.exit_receipts import direct_exit
from tests.test_direct_receipts import both_refuse, reply, terms
from tests.test_order_post_retry import (
    ARCHIVE_PATH,
    BODY,
    ORDERS_PATH,
    POST_PATH,
    _client,
    _patches as _patches,
    _router,
    receipt,
)

BAD = [
    {"status_code": 200},
    {"status_code": 202},
    {"status_code": 206},
    {"status_code": 500},
    {"status_code": None},
    {"status_code": 201.0},
    {"empty_body": True},
    {"empty_body": 0},
    {"success": False},
    {"success": 1},
    {"error": None},
    {"error": "private detail"},
]
SENT = dict(BODY, time_in_force="immediate_or_cancel")
FILLED = {
    "order_id": "example",
    "fill_count": "1.00",
    "remaining_count": "0.00",
    "average_fill_price": "0.45",
}
GOOD = {"status_code": 201, "empty_body": False, "success": True}


@pytest.mark.parametrize("at", ["flat", "envelope", "inner"])
@pytest.mark.parametrize("change", BAD)
def test_contradictions_cannot_prove_a_fill_or_an_acknowledgement(at, change):
    def apply(data):
        if at == "flat":
            return data | change
        if at == "envelope":
            return {"order": data, **change}
        return {"order": data | change}

    both_refuse(apply(reply()))
    sale = reply(average_fill_price="0.35")
    with pytest.raises(ValueError):
        direct_exit(apply(sale), kc.build_order_v2_payload(**terms("no", "sell")))
    result = entry_receipt(apply(FILLED), submitted=SENT)
    assert result.state == "review" and result.order_id is None
    assert result.fill_count is None and result.average_price is None


async def send(response, history, trace):
    route, seen = _router([response], history)
    client = _client(route)
    try:
        return await client._make_authenticated_request("POST", POST_PATH, json_data=dict(SENT))
    finally:
        trace.extend(seen)
        await client.close()


@pytest.mark.parametrize("metadata", [{}, GOOD])
async def test_valid_creation_response_needs_no_recovery(metadata):
    payload = {"order": FILLED | metadata, **metadata}
    trace = []
    result = await send(httpx.Response(201, json=payload), [], trace)
    assert trace == [("POST", POST_PATH)]
    assert result == payload
    assert entry_receipt(result, submitted=SENT).state == "filled"
    sale = reply(average_fill_price="0.35")
    sell = kc.build_order_v2_payload(**terms("no", "sell"))
    checked = direct_exit({"order": sale | metadata, **metadata}, sell)
    assert checked.proceeds == Decimal("0.8125")


@pytest.mark.parametrize(
    "status,headers,change",
    [(s, {}, {}) for s in (200, 202, 203, 204, 206, 207)]
    + [(201, {"Content-Range": "bytes 0-19/50"}, {})]
    + [(201, {}, bad) for bad in BAD],
)
async def test_recheck_identity_once_without_resubmitting(status, headers, change):
    trace = []
    response = httpx.Response(status, headers=headers, json=FILLED | change)
    with pytest.raises(kc.KalshiOrderOutcomeUnknown) as exc:
        await send(response, [], trace)
    assert trace == [("POST", POST_PATH), ("GET", ORDERS_PATH), ("GET", ARCHIVE_PATH)]
    assert "private detail" not in str(exc.value) and FILLED["order_id"] not in str(exc.value)


async def test_even_a_recovered_order_cannot_be_relabelled_as_a_direct_fill():
    trace = []
    response = httpx.Response(206, json=FILLED)
    recovered = await send(response, [receipt(time_in_force="immediate_or_cancel")], trace)
    assert trace == [("POST", POST_PATH), ("GET", ORDERS_PATH), ("GET", ARCHIVE_PATH)]
    assert recovered["recovered_by_client_order_id"] is True
    assert entry_receipt(recovered, submitted=SENT).state == "review"


async def test_reconciliation_rejects_ranges_even_if_the_body_has_a_cursor():
    trace = []

    def handler(req):
        trace.append(req.method)
        return httpx.Response(
            200,
            headers={"Content-Range": "bytes 0-99/120"},
            json={"orders": [], "cursor": ""},
        )

    client = _client(handler)
    try:
        with pytest.raises(kc.KalshiAPIError):
            await client._make_authenticated_request("GET", ORDERS_PATH)
        assert trace == ["GET"]
    finally:
        await client.close()
