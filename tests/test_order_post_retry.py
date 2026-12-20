"""An order-creating POST must never be blindly resent after an ambiguous failure."""
import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.config.trading_mode import trading_scope
from kalshi_toolbox.clients.kalshi_client import (
    KalshiAPIError, KalshiClient, KalshiOrderNotSent, KalshiOrderOutcomeUnknown)

POST_PATH = "/trade-api/v2/portfolio/events/orders"
ORDERS_PATH = "/trade-api/v2/portfolio/orders"
BODY = {"ticker": "T", "client_order_id": "coid-1", "side": "bid"}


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


def _router(post_behaviors, orders, pages=None, get_behavior=None):
    log = []
    queries = []

    def handle(req):
        log.append((req.method, req.url.path))
        if req.method == "POST":
            b = post_behaviors.pop(0)
            if isinstance(b, Exception):
                raise b
            return b
        assert req.url.path == ORDERS_PATH
        queries.append(dict(req.url.params))
        if get_behavior is not None:
            return get_behavior()
        if pages is not None:
            return httpx.Response(200, json=pages[req.url.params.get("cursor")])
        return httpx.Response(200, json={"orders": orders, "cursor": ""})
    handle.queries = queries
    return handle, log


async def test_timeout_then_found_returns_order_without_resend():
    h, log = _router([httpx.ReadTimeout("t")],
                     [{"order_id": "o9", "client_order_id": "coid-1"}])
    r = await _client(h)._make_authenticated_request("POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert r["order_id"] == "o9" and r["recovered_by_client_order_id"]
    assert [m for m, _ in log].count("POST") == 1


async def test_5xx_not_found_raises_unknown_and_never_resends():
    h, log = _router([httpx.Response(503)], [{"order_id": "x", "client_order_id": "other"}])
    with pytest.raises(KalshiOrderOutcomeUnknown):
        await _client(h)._make_authenticated_request("POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert [m for m, _ in log].count("POST") == 1


async def test_timeout_not_found_raises_unknown_with_exactly_one_post():
    h, log = _router([httpx.ReadTimeout("t")], [])
    with pytest.raises(KalshiOrderOutcomeUnknown):
        await _client(h)._make_authenticated_request(
            "POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert [m for m, _ in log].count("POST") == 1


async def test_409_duplicate_is_looked_up():
    h, log = _router([httpx.Response(409, json={"error": "dup"})],
                     [{"order_id": "o1", "client_order_id": "coid-1"}])
    r = await _client(h)._make_authenticated_request("POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert r["order_id"] == "o1"


async def test_unknown_is_a_kalshi_api_error():
    assert issubclass(KalshiOrderOutcomeUnknown, KalshiAPIError)


async def test_connect_error_still_retried():
    ok = httpx.Response(200, json={"order_id": "o2"})
    h, log = _router([httpx.ConnectError("c"), ok], [])
    r = await _client(h)._make_authenticated_request("POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert r == {"order_id": "o2"}
    assert [m for m, _ in log].count("POST") == 2


async def test_get_still_retries_on_5xx():
    n = {"i": 0}

    def handle(req):
        n["i"] += 1
        return httpx.Response(503) if n["i"] < 3 else httpx.Response(200, json={"ok": 1})
    r = await _client(handle)._make_authenticated_request("GET", "/trade-api/v2/portfolio/balance")
    assert r == {"ok": 1} and n["i"] == 3


class _OkGovernor:
    def __init__(self, *a, **k):
        pass

    async def check(self):
        from types import SimpleNamespace
        return SimpleNamespace(halted=False, reasons=[], current_equity_cents=10_000_000)


async def test_place_order_end_to_end_recovers_after_timeout():
    h, log = _router([httpx.ReadTimeout("t")],
                     [{"order_id": "rec-7", "client_order_id": "coid-1"}])
    with patch("kalshi_toolbox.risk.risk_governor.RiskGovernor", _OkGovernor):
        resp = await _client(h).place_order(
            "T", "coid-1", side="no", action="buy", count=1, type_="limit", no_price=90)
    assert [m for m, _ in log].count("POST") == 1
    assert resp["order"]["order_id"] == "rec-7"


@pytest.mark.parametrize("failure", [
    lambda: httpx.Response(400, json={"error": "bad"}),
    lambda: (_ for _ in ()).throw(httpx.ReadError("boom")),
])
async def test_lookup_failure_raises_unknown_with_one_post(failure):
    h, log = _router([httpx.ReadTimeout("t")], [], get_behavior=failure)
    with pytest.raises(KalshiOrderOutcomeUnknown):
        await _client(h)._make_authenticated_request(
            "POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert [m for m, _ in log].count("POST") == 1


async def test_lookup_query_carries_ticker_and_limit():
    h, _ = _router([httpx.ReadTimeout("t")],
                   [{"order_id": "o", "client_order_id": "coid-1"}])
    await _client(h)._make_authenticated_request(
        "POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert h.queries[0]["ticker"] == "T" and h.queries[0]["limit"] == "200"


async def test_lookup_follows_cursor_to_page_two():
    pages = {None: {"orders": [{"order_id": "a", "client_order_id": "x"}], "cursor": "c2"},
             "c2": {"orders": [{"order_id": "p2", "client_order_id": "coid-1"}], "cursor": ""}}
    h, log = _router([httpx.ReadTimeout("t")], [], pages=pages)
    r = await _client(h)._make_authenticated_request(
        "POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert r["order_id"] == "p2"
    assert [m for m, _ in log].count("POST") == 1


async def test_duplicate_json_on_created_order_is_not_fill_evidence():
    duplicate = httpx.Response(201, content=b'{"order_id":"o","fill_count":"1","fill_count":"2"}')
    handle, log = _router([duplicate], [])
    with pytest.raises(KalshiOrderOutcomeUnknown):
        await _client(handle)._make_authenticated_request(
            "POST", POST_PATH, json_data=BODY, ambiguous_order_create=True
        )
    assert [method for method, _ in log] == ["POST", "GET"]


@pytest.mark.parametrize("method", ["POST", "DELETE"])
async def test_mode_change_during_rate_delay_cannot_reach_transport(monkeypatch, method):
    monkeypatch.setattr(settings.trading, "live_trading_enabled", True)
    monkeypatch.setattr(settings.trading, "paper_trading_mode", False)
    handle, log = _router([], [])
    client = _client(handle)

    async def switch(*_):
        monkeypatch.setattr(settings.trading, "live_trading_enabled", False)
        monkeypatch.setattr(settings.trading, "paper_trading_mode", True)

    with trading_scope(True), patch(
        "kalshi_toolbox.clients.kalshi_client.asyncio.sleep", side_effect=switch
    ):
        with pytest.raises(KalshiAPIError, match="no longer permits writes"):
            await client._make_authenticated_request(method, POST_PATH, json_data=BODY)
    assert not log


async def test_late_worker_inherits_revocation_after_run_ends(monkeypatch):
    monkeypatch.setattr(settings.trading, "live_trading_enabled", True)
    monkeypatch.setattr(settings.trading, "paper_trading_mode", False)
    handle, log = _router([], [])
    client = _client(handle)
    release = asyncio.Event()

    async def late():
        await release.wait()
        await client._make_authenticated_request("POST", POST_PATH, json_data=BODY)

    with trading_scope(True):
        task = asyncio.create_task(late())
    release.set()
    with pytest.raises(KalshiAPIError, match="no longer permits writes"):
        await task
    assert not log


async def test_paper_run_cannot_be_promoted_by_a_global_setting(monkeypatch):
    monkeypatch.setattr(settings.trading, "live_trading_enabled", False)
    monkeypatch.setattr(settings.trading, "paper_trading_mode", True)
    handle, log = _router([], [])
    client = _client(handle)
    with trading_scope(False):
        monkeypatch.setattr(settings.trading, "live_trading_enabled", True)
        monkeypatch.setattr(settings.trading, "paper_trading_mode", False)
        with pytest.raises(KalshiAPIError, match="no longer permits writes"):
            await client._make_authenticated_request("POST", POST_PATH, json_data=BODY)
        assert await client._make_authenticated_request("GET", ORDERS_PATH) == {
            "orders": [], "cursor": ""
        }
    assert log == [("GET", ORDERS_PATH)]


@pytest.mark.parametrize(("endpoint", "body"), [
    ("portfolio/balance", b'{"balance":0,"balance":10000}'),
    ("portfolio/positions", b'{"market_positions":[{"ticker":"fictional"}],"market_positions":[]}'),
    ("portfolio/orders", b'{"orders":[1],"orders":[]}'),
    ("portfolio/fills", b'{"fills":[{"price":NaN}]}'),
    ("markets/SAMPLE", b'{"market":{"yes_ask_dollars":"0.61","yes_ask_dollars":"0.21"}}'),
])
async def test_ambiguous_account_or_quote_read_does_not_override_evidence(endpoint, body):
    calls = []

    def handle(request):
        calls.append(request.method)
        return httpx.Response(200, content=body)

    async with _client(handle) as client:
        with pytest.raises(KalshiAPIError, match="Invalid exchange JSON") as error:
            await client._make_authenticated_request("GET", "/trade-api/v2/" + endpoint)
    assert "fictional" not in str(error.value)
    assert calls == ["GET"]


async def test_stop_during_transport_delay_refuses_before_first_attempt(tmp_path, monkeypatch):
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path))
    handle, calls = _router([httpx.Response(201, json={"order_id": "unexpected"})], [])
    client = _client(handle)

    async def trip(*_):
        (tmp_path / "TRADING_HALTED").write_text("private stop reason")

    with patch("kalshi_toolbox.risk.risk_governor.RiskGovernor", _OkGovernor), patch(
        "kalshi_toolbox.clients.kalshi_client.asyncio.sleep", side_effect=trip
    ):
        with pytest.raises(KalshiOrderNotSent, match="MANUAL_HALT") as refusal:
            await client.place_order("T", "coid-1", side="no", action="buy", count=1,
                                     type_="limit", no_price=50)
    assert calls == [] and "private stop reason" not in str(refusal.value)
    await client.close()


@pytest.mark.parametrize("first", [httpx.Response(429), httpx.ConnectTimeout("timeout")])
async def test_a_stop_before_retry_does_not_claim_the_first_attempt_was_unsent(tmp_path, monkeypatch, first):
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path))
    handler, calls = _router([first, httpx.Response(201, json={})], [])
    client = _client(handler)

    async def stop_after_one(*_):
        if calls:
            (tmp_path / "TRADING_HALTED").write_text("stop")

    with patch("kalshi_toolbox.clients.kalshi_client.asyncio.sleep", side_effect=stop_after_one):
        with pytest.raises(KalshiOrderOutcomeUnknown, match="MANUAL_HALT"):
            await client._make_authenticated_request(
                "POST", POST_PATH, json_data=BODY, ambiguous_order_create=True
            )
    assert calls == [("POST", POST_PATH)]
    await client.close()


async def test_halt_does_not_prevent_reading_an_ambiguous_order(tmp_path, monkeypatch):
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path))
    calls = []

    def handler(req):
        calls.append(req.method)
        if req.method == "POST":
            (tmp_path / "TRADING_HALTED").write_text("stop")
            raise httpx.ReadTimeout("unknown")
        return httpx.Response(200, json={
            "orders": [{"order_id": "recovered", "client_order_id": "coid-1"}], "cursor": "",
        })

    client = _client(handler)
    result = await client._make_authenticated_request(
        "POST", POST_PATH, json_data=BODY, ambiguous_order_create=True
    )
    assert result["order_id"] == "recovered" and calls == ["POST", "GET"]
    await client.close()


@pytest.mark.parametrize("target", ["moved", "relative", "linked", "replaced", "removed"])
async def test_order_never_switches_halt_directory_during_a_wait(tmp_path, monkeypatch, target):
    runtime = tmp_path / "initial"
    runtime.mkdir()
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(runtime))
    handler, calls = _router([httpx.Response(201, json={})], [])
    client = _client(handler)

    async def change(*_):
        if target == "linked":
            (runtime / "TRADING_HALTED").symlink_to(tmp_path / "missing")
        elif target in {"replaced", "removed"}:
            runtime.rename(tmp_path / "original")
            if target == "replaced":
                runtime.mkdir()
        else:
            other = "tmp" if target == "relative" else str(tmp_path / "other")
            monkeypatch.setenv("KALSHI_RUNTIME_DIR", other)

    with patch("kalshi_toolbox.clients.kalshi_client.asyncio.sleep", side_effect=change):
        with pytest.raises(KalshiOrderNotSent, match="MANUAL_HALT"):
            await client._make_authenticated_request(
                "POST", POST_PATH, json_data=BODY, ambiguous_order_create=True
            )
    assert not calls
    await client.close()


@pytest.mark.parametrize("initial", ["invalid", "halted", "clear"])
async def test_order_keeps_the_original_stop_across_governor_check(tmp_path, monkeypatch, initial):
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", "relative" if initial == "invalid" else str(tmp_path))
    if initial == "halted":
        (tmp_path / "TRADING_HALTED").touch()
    handle, calls = _router([httpx.Response(201, json={})], [])

    class ChangeWhileChecking(_OkGovernor):
        async def check(self):
            monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path / "other"))
            return await super().check()

    async with _client(handle) as client:
        with patch("kalshi_toolbox.risk.risk_governor.RiskGovernor", ChangeWhileChecking):
            with pytest.raises(KalshiOrderNotSent, match="MANUAL_HALT"):
                await client.place_order("T", "coid-1", side="no", action="buy", count=1,
                                         type_="limit", no_price=50)
    assert not calls
