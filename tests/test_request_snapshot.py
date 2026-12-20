"""Receipts and recovery must refer to the request actually serialized."""

import json

import httpx
import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiOrderBlocked, KalshiOrderOutcomeUnknown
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

ECHO = {"order_id": "example", "client_order_id": BODY["client_order_id"]}


@pytest.mark.parametrize(
    "change", [
        {"client_order_id": "other"}, {"price": "0.47"}, {"subaccount": False},
        {"ticker": object()},
    ]
)
async def test_changed_request_during_account_check_refuses_locally(change):
    sent = dict(BODY, subaccount=0)
    route, seen = _router([httpx.Response(201, json=ECHO)], [])

    async def account():
        sent.update(change)
        return True

    client = _client(route)
    try:
        with pytest.raises(KalshiOrderBlocked):
            await client._make_authenticated_request(
                "POST", POST_PATH, json_data=sent, guarded_account=account
            )
    finally:
        await client.close()
    assert seen == []


@pytest.mark.parametrize("where", ["request", "query"])
async def test_reservation_check_cannot_redirect_the_prepared_order(where):
    sent, params = dict(BODY), {"subaccount": 0}
    route, seen = _router([httpx.Response(201, json=ECHO)], [])

    def change():
        target = params if where == "query" else sent
        target.update(subaccount=1)
        return True

    client = _client(route)
    try:
        with pytest.raises(KalshiOrderBlocked):
            await client._make_authenticated_request(
                "POST", POST_PATH, json_data=sent, params=params, guarded_intent=change
            )
    finally:
        await client.close()
    assert not seen


@pytest.mark.parametrize("response", ["original", "changed", "lost"])
async def test_changes_after_transport_cannot_redirect_acknowledgment_or_lookup(response):
    sent = dict(BODY)
    behavior = {
        "original": httpx.Response(201, json=ECHO),
        "changed": httpx.Response(201, json=dict(ECHO, client_order_id="other")),
        "lost": httpx.ReadTimeout("ambiguous"),
    }[response]
    history = [receipt()] if response == "lost" else [receipt(client_order_id="other")]
    route, seen = _router([behavior], history)

    def handler(req):
        if req.method == "POST":
            assert json.loads(req.content) == BODY
            sent.update(client_order_id="other")
        return route(req)

    client = _client(handler)
    try:
        async def submit():
            return await client._make_authenticated_request("POST", POST_PATH, json_data=sent)

        if response == "changed":
            with pytest.raises(KalshiOrderOutcomeUnknown):
                await submit()
        else:
            result = await submit()
            assert result["client_order_id"] == BODY["client_order_id"]
            assert result.get("recovered_by_client_order_id", False) is (response == "lost")
    finally:
        await client.close()
    expected = [("POST", POST_PATH)]
    if response != "original":
        expected.extend([("GET", ORDERS_PATH), ("GET", ARCHIVE_PATH)])
    assert seen == expected
