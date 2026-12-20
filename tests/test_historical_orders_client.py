"""The real KalshiClient over httpx.MockTransport: 404 classification and the archive lookup."""
import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from kalshi_toolbox.clients.kalshi_client import (
    KalshiAPIError, KalshiClient, KalshiOrderOutcomeUnknown)
from kalshi_toolbox.jobs.execute import reconcile_resting_exit
from tests.test_resting_exit_reconcile import _db, _order, _row

HIST_PATH = "/trade-api/v2/historical/orders"


def _client(handler):
    with patch.object(KalshiClient, "_load_private_key", lambda self: None):
        c = KalshiClient()
    c.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return c


@pytest.fixture(autouse=True)
def _patches():
    with patch.object(KalshiClient, "_sign_request", lambda self, *a: "sig"), \
         patch("kalshi_toolbox.clients.kalshi_client.asyncio.sleep", AsyncMock()):
        yield


# ---- (1) status_code is set only for a definitive error response --------------------------

@pytest.mark.parametrize("status", [404, 400])
async def test_definitive_error_status_is_carried(status):
    c = _client(lambda req: httpx.Response(status, json={"error": "x"}))
    with pytest.raises(KalshiAPIError) as ei:
        await c.get_order("o1")
    assert ei.value.status_code == status


def _timeout(req):
    raise httpx.ReadTimeout("t")


@pytest.mark.parametrize("handler", [lambda req: httpx.Response(503), _timeout],
                         ids=["503-after-retries", "read-timeout"])
async def test_retried_failures_have_no_status_code(handler):
    c = _client(handler)
    with pytest.raises(KalshiAPIError) as ei:
        await c.get_order("o1")
    assert ei.value.status_code is None


def test_outcome_unknown_has_no_status_code():
    assert KalshiOrderOutcomeUnknown("x").status_code is None


# ---- (2) get_historical_orders request shape ---------------------------------------------

async def test_historical_orders_request_shape():
    seen = []

    def handle(req):
        seen.append((req.method, req.url.path, dict(req.url.params)))
        return httpx.Response(200, json={"orders": [], "cursor": ""})
    c = _client(handle)
    await c.get_historical_orders("RX-1")
    await c.get_historical_orders("RX-1", cursor="c2")
    assert seen[0] == ("GET", HIST_PATH, {"ticker": "RX-1", "limit": "1000"})
    assert seen[1] == ("GET", HIST_PATH, {"ticker": "RX-1", "limit": "1000", "cursor": "c2"})


# ---- (3) end to end: get_order 404 -> archived page 2 -> booked once ---------------------

@pytest.mark.parametrize("present", [True, False], ids=["verified", "missing"])
def test_404_then_archived_page_two_books_the_fill_once(tmp_path, present):
    calls = []

    def handle(req):
        cursor = req.url.params.get("cursor")
        calls.append((req.url.path, cursor))
        assert req.method == "GET"
        if req.url.path.endswith("/fills"):
            required = {"subaccount": "0", "ticker": "RX-1", "limit": "1000"}
            if req.url.path == "/trade-api/v2/portfolio/fills":
                assert dict(req.url.params) == {**required, "order_id": "o1"}
                return httpx.Response(200, json={"fills": [], "cursor": ""})
            assert req.url.path == "/trade-api/v2/historical/fills"
            if cursor is None:
                assert dict(req.url.params) == required
                return httpx.Response(200, json={"fills": [
                    {"order_id": "other", "fill_id": "other-fill", "ticker": "RX-1"}
                ], "cursor": "f2"})
            assert dict(req.url.params) == {**required, "cursor": "f2"}
            fill = {
                "order_id": "o1", "ticker": "RX-1", "book_side": "ask",
                "fill_id": "f1", "trade_id": "f1", "count_fp": "10.00",
                "yes_price_dollars": "0.62", "no_price_dollars": "0.38",
                "fee_cost": "0.01", "is_taker": True, "created_time": "2026-01-01T00:00:01Z",
            }
            return httpx.Response(200, json={"fills": [fill] if present else [], "cursor": ""})
        if req.url.path == "/trade-api/v2/portfolio/orders/o1":
            return httpx.Response(404, json={"error": "not_found"})
        assert req.method == "GET" and req.url.path == HIST_PATH
        assert req.url.params["ticker"] == "RX-1" and req.url.params["limit"] == "1000"
        if not req.url.params.get("cursor"):
            return httpx.Response(200, json={
                "orders": [_order(3, "executed", oid="other")["order"]], "cursor": "c2"})
        assert req.url.params["cursor"] == "c2"
        return httpx.Response(200, json={
            "orders": [_order(10, "executed")["order"]], "cursor": ""})

    async def go():
        db = await _db(tmp_path)
        (pos,) = await db.get_open_live_positions()
        result = await reconcile_resting_exit(pos, _client(handle), db)
        return result, await _row(db), await db.get_all_trade_logs()
    result, row, logs = asyncio.run(go())
    lookup = [("/trade-api/v2/portfolio/orders/o1", None), (HIST_PATH, None), (HIST_PATH, "c2")]
    assert calls == lookup + [
        ("/trade-api/v2/portfolio/fills", None),
        ("/trade-api/v2/historical/fills", None),
        ("/trade-api/v2/historical/fills", "f2"),
    ] + lookup
    if not present:
        assert result == "unchanged" and row == ("open", 10, "o1", 0.0) and logs == []
        return
    assert result == "closed" and row == ("closed", 10, None, None)
    # Gross proceeds use the 62-cent execution, never the 60-cent limit.
    assert len(logs) == 1 and logs[0].quantity == 10 and logs[0].pnl == pytest.approx(2.2)
