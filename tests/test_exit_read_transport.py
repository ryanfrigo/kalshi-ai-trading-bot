"""Exercise the real HTTP serialization and strict parser on an in-memory transport."""

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiClient
from tests.test_exit_recovery import assert_held, pending, review


@pytest.mark.parametrize(
    "issue",
    [
        "good",
        "malformed_first",
        "dup_fields",
        "status_and_result",
        "detail_error",
        "failed_detail",
        "reported_404",
        "nested_partial",
        "changed_price",
        "failed_refresh",
        "bad_path",
        "wrong_root",
        "different_client",
        "missing_last_page",
        "loop",
    ],
)
async def test_only_read_verified_primary_exit_history(tmp_path, monkeypatch, issue):
    db, held, history = await pending(tmp_path)
    monkeypatch.setattr("kalshi_toolbox.clients.kalshi_client.asyncio.sleep", AsyncMock())
    requests = []
    path = "/trade-api/v2/"
    if issue == "bad_path":
        history.order["order_id"] = "unverified/extra"

    def handle(req):
        assert req.method == "GET" and not req.content and req.url.host == "fixture.invalid"
        route = req.url.path.removeprefix(path)
        params = dict(req.url.params)
        requests.append((route, params))
        if route == "portfolio/orders/fiction-order":
            payload = {"order": history.order}
            if issue == "detail_error":
                payload["error"] = {"message": "private"}
            if issue == "failed_detail":
                payload["success"] = False
            if issue == "reported_404":
                payload["status_code"] = 404
            if issue == "nested_partial":
                payload["order"] = dict(history.order, status_code=206)
            if issue == "changed_price":
                payload["yes_price_dollars"] = "0.0001"
            if issue == "failed_refresh" and requests.count((route, params)) == 2:
                payload["empty_body"] = True
            if issue == "different_client":
                payload["client_order_id"] = "other"
            if issue == "wrong_root":
                payload["exchange_index"] = 2
            return httpx.Response(200, json=payload)
        assert params["ticker"] == "FICTION" and params["subaccount"] == "0"
        assert route in history.pages
        key = route.split("/")[-1]
        assert ("order_id" in params) == (route == "portfolio/fills")
        payload = {key: history.pages[route][0], "cursor": ""}
        if route == "portfolio/fills":
            assert params["order_id"] == "fiction-order"
            if issue == "status_and_result":
                payload["error"] = {"code": "bad"}
            if issue == "malformed_first" and requests.count((route, params)) == 1:
                return httpx.Response(200, content=b"{")
            if issue == "dup_fields" and requests.count((route, params)) == 1:
                raw = httpx.Response(200, json=payload).content
                return httpx.Response(200, content=b'{"fills": [],' + raw[1:])
        if route == "historical/fills":
            if "cursor" not in params or issue == "loop":
                payload["cursor"] = "private-next"
            elif issue == "missing_last_page":
                del payload["cursor"]
            else:
                assert params["cursor"] == "private-next"
        return httpx.Response(200, json=payload)

    client = KalshiClient.__new__(KalshiClient)
    client.api_key = "test"
    client._sign_request = MagicMock(return_value="fixture")
    client.base_url = "https://fixture.invalid"
    client.logger = MagicMock()
    client.max_retries = 3
    client.backoff_factor = 0
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        client.client = http
        if issue == "good":
            assert await review(db, held, client) == "closed"
            assert [route for route, _ in requests] == [
                "portfolio/orders",
                "historical/orders",
                "portfolio/orders/fiction-order",
                "portfolio/fills",
                "historical/fills",
                "historical/fills",
                "portfolio/orders/fiction-order",
            ]
        else:
            await assert_held(db, held, client)
    assert "private" not in str(client.logger.mock_calls)
    if issue == "bad_path":
        assert [route for route, _ in requests] == ["portfolio/orders", "historical/orders"]
    if issue in ("reported_404", "failed_refresh"):
        assert [route for route, _ in requests].count("historical/orders") == 1
        assert [route for route, _ in requests].count("portfolio/orders/fiction-order") == (
            2 if issue == "failed_refresh" else 1
        )
    if issue in ("dup_fields", "malformed_first"):
        assert [route for route, _ in requests].count("portfolio/fills") == 1
