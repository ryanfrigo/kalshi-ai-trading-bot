"""An order-creating POST must never be blindly resent after an ambiguous failure."""
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from kalshi_toolbox.clients.kalshi_client import (
    KalshiAPIError, KalshiClient, KalshiOrderOutcomeUnknown)

POST_PATH = "/trade-api/v2/portfolio/events/orders"
ORDERS_PATH = "/trade-api/v2/portfolio/orders"
ARCHIVE_PATH = "/trade-api/v2/historical/orders"
BODY = {"ticker": "T", "client_order_id": "coid-1", "side": "bid", "price": "0.4600",
        "count": "1.00", "time_in_force": "good_till_canceled"}


def receipt(oid="order-1", **changes):
    fields = dict(order_id=oid, client_order_id="coid-1", ticker="T", book_side="bid",
                  outcome_side="yes", initial_count_fp="1.00", fill_count_fp="1.00",
                  remaining_count_fp="0.00", status="executed",
                  yes_price_dollars="0.4600", no_price_dollars="0.5400")
    return dict(fields, **changes)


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


def _router(post_behaviors, orders, pages=None, get_behavior=None, archive=None):
    log = []
    queries = []

    def handle(req):
        log.append((req.method, req.url.path))
        if req.method == "POST":
            b = post_behaviors.pop(0)
            if isinstance(b, Exception):
                raise b
            return b
        if req.url.path == ARCHIVE_PATH:
            return httpx.Response(200, json=archive if archive is not None else {"orders": [], "cursor": ""})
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
                     [receipt("o9")])
    r = await _client(h)._make_authenticated_request("POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert r["order_id"] == "o9" and r["recovered_by_client_order_id"]
    assert [m for m, _ in log].count("POST") == 1


@pytest.mark.parametrize("bad", [
    {"ticker": "other"}, {"market_ticker": "other"}, {"order_id": " "},
    {"exchange_index": 8}, {"subaccount_number": 3}, {"subaccount": False},
    {"book_side": "ask", "outcome_side": "no"}, {"outcome_side": "no"},
    {"status": "unknown"}, {"fill_count_fp": None}, {"fill_count_fp": "2.00"},
    {"fill_count_fp": "0.01"}, {"initial_count_fp": "0.50"}, {"initial_count_fp": None},
    {"remaining_count_fp": "0.10"}, {"remaining_count_fp": None},
    {"yes_price_dollars": "0.4500", "no_price_dollars": "0.5500"},
    {"no_price_dollars": "0.4400"}, {"time_in_force": "immediate_or_cancel"},
    {"reduce_only": True},
    {"no_price": 56}, {"yes_price": 45}, {"no_price_dollars": "0.54000"},
    {"initial_count": 2}, {"fill_count": True}, {"remaining_count": 1},
])
async def test_timeout_does_not_recover_a_different_or_incomplete_order(bad):
    h, trace = _router([httpx.ReadTimeout("private")], [receipt(**bad)])
    with pytest.raises(KalshiOrderOutcomeUnknown):
        await _client(h)._make_authenticated_request("POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert [m for m, _ in trace].count("POST") == 1


@pytest.mark.parametrize("tail", [
    {"orders": [receipt("second")], "cursor": ""},
    {"orders": [receipt(client_order_id="someone-else")], "cursor": ""},
    {"orders": [receipt(status="canceled")], "cursor": ""},
    {"orders": None}, {"orders": "bad"}, {"orders": [{}], "cursor": "again"},
])
@pytest.mark.parametrize("archive", [True, False])
async def test_read_the_whole_request_history_before_accepting_a_match(tail, archive):
    pages = {None: {"orders": [receipt()], "cursor": "again"}, "again": tail}
    h, trace = _router([httpx.Response(409)], [receipt()], pages=None if archive else pages,
                       archive=tail if archive else None)
    with pytest.raises(KalshiOrderOutcomeUnknown):
        await _client(h)._make_authenticated_request("POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert [m for m, _ in trace].count("POST") == 1


async def test_unchanged_archive_copy_does_not_claim_a_second_order():
    h, trace = _router([httpx.ReadTimeout("t")], [receipt()], archive={"orders": [receipt()], "cursor": ""})
    result = await _client(h)._make_authenticated_request("POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert result["recovered_by_client_order_id"]
    assert [p for _, p in trace] == [POST_PATH, ORDERS_PATH, ARCHIVE_PATH]


@pytest.mark.parametrize("response", [
    httpx.Response(408), httpx.Response(201), httpx.Response(201, json=[]),
    httpx.Response(201, json={"order_id": "1", "client_order_id": "other"}),
    httpx.Response(201, content=b'{"order_id": "1", "order_id": "2"}'),
    httpx.Response(201, content=b'{"order_id": "1", "fill_count": NaN}'),
    httpx.Response(201, json={"order_id": "1", "subaccount_number": 2}),
    httpx.Response(201, json={"order_id": "1", "side": "ask"}),
    httpx.Response(201, json={"order_id": "1", "price": "0.52"}),
    httpx.Response(201, json={"order_id": "1", "fill_count": "1", "fill_count_fp": "0"}),
    httpx.Response(201, json={"order_id": "1", "fill_count": "1", "average_fill_price": "0.47"}),
    httpx.Response(201, json={"order_id": "1", "reduce_only_ioc": True}),
    httpx.Response(201, json={"order_id": "1", "market_ticker": "other"}),
    httpx.Response(201, json={"order": {"order_id": "1"}, "order_id": "other"}),
    httpx.Response(201, json={"unexpected": "1"}), httpx.Response(201, content=b"invalid"),
])
async def test_unverifiable_post_routes_to_read_only_review_even_without_internal_hint(response):
    h, trace = _router([response], [])
    with pytest.raises(KalshiOrderOutcomeUnknown):
        await _client(h)._make_authenticated_request("POST", POST_PATH, json_data=BODY)
    assert [p for _, p in trace] == [POST_PATH, ORDERS_PATH, ARCHIVE_PATH]


@pytest.mark.parametrize("request_id", ["", None, "blank space", True])
async def test_missing_request_id_is_rejected_before_transport(request_id):
    h, trace = _router([httpx.Response(201, json={"order_id": "o1"})], [])
    with pytest.raises(KalshiAPIError):
        await _client(h)._make_authenticated_request(
            "POST", POST_PATH, json_data=dict(BODY, client_order_id=request_id), ambiguous_order_create=True
        )
    assert not trace


async def test_incomplete_lookup_does_not_echo_request_details(capsys):
    h, _ = _router([httpx.ReadTimeout("private transport detail")], [])
    with pytest.raises(KalshiOrderOutcomeUnknown) as error:
        await _client(h)._make_authenticated_request("POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    out = capsys.readouterr()
    text = str(error.value) + out.out + out.err
    assert "coid-1" not in text and "private transport" not in text


@pytest.mark.parametrize("tif", ["immediate_or_cancel", "fill_or_kill"])
async def test_resting_ack_is_incompatible_with_immediate_request(tif):
    order = receipt(status="resting", fill_count_fp="0.00", remaining_count_fp="1.00")
    h, trace = _router([httpx.ReadTimeout("t")], [order])
    with pytest.raises(KalshiOrderOutcomeUnknown):
        await _client(h)._make_authenticated_request(
            "POST", POST_PATH, json_data=dict(BODY, time_in_force=tif), ambiguous_order_create=True)
    assert [m for m, _ in trace].count("POST") == 1


async def test_canceled_order_with_partial_fill_is_visible_but_never_marked_as_fresh():
    order = receipt(status="canceled", fill_count_fp="0.25")
    h, trace = _router([httpx.ReadTimeout("t")], [order])
    out = await _client(h)._make_authenticated_request(
        "POST", POST_PATH, json_data=dict(BODY, time_in_force="immediate_or_cancel"), ambiguous_order_create=True)
    assert out["fill_count_fp"] == "0.25" and out["recovered_by_client_order_id"] is True
    assert "fill_count" not in out and [m for m, _ in trace].count("POST") == 1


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
                     [receipt("o1")])
    r = await _client(h)._make_authenticated_request("POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert r["order_id"] == "o1"


async def test_unknown_is_a_kalshi_api_error():
    assert issubclass(KalshiOrderOutcomeUnknown, KalshiAPIError)


@pytest.mark.parametrize("error", [httpx.ConnectError("c"), httpx.ConnectTimeout("slow")])
async def test_connect_error_needs_new_prechecks_before_any_future_submission(error):
    h, log = _router([error, httpx.Response(200, json={"order_id": "o2"})], [])
    with pytest.raises(KalshiOrderOutcomeUnknown):
        await _client(h)._make_authenticated_request("POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert [m for m, _ in log].count("POST") == 1


async def test_throttling_refuses_order_without_an_automatic_resend():
    h, log = _router([httpx.Response(429), httpx.Response(200, json={"order_id": "o2"})], [])
    with pytest.raises(KalshiAPIError) as exc:
        await _client(h)._make_authenticated_request("POST", POST_PATH, json_data=BODY)
    assert exc.value.status_code == 429
    assert log == [("POST", POST_PATH)]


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
                     [receipt("rec-7", outcome_side="no", book_side="ask", yes_price_dollars="0.1000", no_price_dollars="0.9000")])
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
                   [receipt("o")])
    await _client(h)._make_authenticated_request(
        "POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert h.queries[0]["ticker"] == "T" and h.queries[0]["limit"] == "200"


async def test_lookup_follows_cursor_to_page_two():
    pages = {None: {"orders": [{"order_id": "a", "client_order_id": "x"}], "cursor": "c2"},
             "c2": {"orders": [receipt("p2")], "cursor": ""}}
    h, log = _router([httpx.ReadTimeout("t")], [], pages=pages)
    r = await _client(h)._make_authenticated_request(
        "POST", POST_PATH, json_data=BODY, ambiguous_order_create=True)
    assert r["order_id"] == "p2"
    assert [m for m, _ in log].count("POST") == 1
