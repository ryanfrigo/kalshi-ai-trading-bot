"""Ambiguous exchange data must stop the review even if the next read looks ordinary."""

import traceback
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from kalshi_toolbox.clients import kalshi_client as kc
from tests.test_order_post_retry import _client


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(kc.asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(kc.KalshiClient, "_sign_request", lambda self, *args: "mock")


@pytest.mark.parametrize(
    "path, payload",
    [
        ("portfolio/balance", b'{"balance":10,"balance":999}'),
        ("portfolio/balance", rb'{"balance":10,"bal\u0061nce":999}'),
        ("portfolio/positions", b'{"market_positions":[{"position":9,"position":0}]}'),
        ("portfolio/settlements", b'{"settlements":[],"cursor":"sentinel","cursor":""}'),
        ("portfolio/orders", b'{"orders":[{"ticker":"sentinel","ticker":"other"}]}'),
        ("historical/fills", b'{"fills":[],"fills":[]}'),
        ("markets", b'{"markets":[{"yes_ask":42,"yes_ask":42}]}'),
        ("markets/FICTION", b'{"market":{"yes_ask":1e999}}'),
        ("markets/FICTION/orderbook", b'{"orderbook":{"yes":[[NaN,42]]}}'),
        ("markets/FICTION/history", b'{"history":[-Infinity]}'),
        ("portfolio/positions", b'{"payload":"sentinel"'),
        ("portfolio/positions", b"\xff"),
        ("portfolio/positions", b" " * 10),
        ("portfolio/positions", b"null"),
        ("portfolio/positions", b"[]"),
        ("portfolio/positions", b"true"),
        pytest.param("markets", b'{"nested":' + b"[" * 64 + b"]" * 64 + b"}", id="too-deep"),
    ],
)
async def test_invalid_page_is_never_hidden_by_a_retry(path, payload, capsys):
    requests = []

    def handle(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(200, content=payload)
        return httpx.Response(200, json={"market_positions": []})

    client = _client(handle)
    try:
        with pytest.raises(kc.KalshiAPIError) as caught:
            await client._make_authenticated_request(
                "GET", "/trade-api/v2/" + path, require_auth=path.startswith("portfolio")
            )
        assert len(requests) == 1
        assert caught.value.status_code is None
        output = capsys.readouterr()
        assert (
            "sentinel"
            not in "".join(traceback.format_exception(caught.value)) + output.out + output.err
        )
    finally:
        await client.close()


@pytest.mark.parametrize("status", [202, 204, 206])
async def test_read_requires_a_complete_success(status):
    def handler(_):
        return httpx.Response(status, json={"market_positions": []})

    client = _client(handler)
    try:
        with pytest.raises(kc.KalshiAPIError):
            await client.get_positions()
    finally:
        await client.close()


def test_boundary_counts_containers_and_ignores_brackets_in_strings():
    from kalshi_toolbox.utils.strict_json import exchange_object

    nested = b"[" * 63 + b'"[[[{{{{"' + b"]" * 63
    assert exchange_object(b'{"ok":' + nested + b"}").keys() == {"ok"}
    with pytest.raises(ValueError):
        exchange_object(b'{"extra":[' + nested + b"]}")


async def test_failed_decoding_cannot_be_hidden_by_another_page():
    requests = []

    def handle(request):
        requests.append(request)
        if len(requests) == 1:
            raise httpx.DecodingError("fictional data")
        return httpx.Response(200, json={"market_positions": []})

    client = _client(handle)
    try:
        with pytest.raises(kc.KalshiAPIError, match="Invalid or incomplete"):
            await client.get_positions()
        assert len(requests) == 1
    finally:
        await client.close()


async def test_retry_reads_refresh_the_timestamp_and_keep_the_query_out_of_the_signature():
    requests = []

    def handle(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"market_positions": [], "cursor": ""})

    client = _client(handle)
    try:
        with patch.object(kc, "time") as clock, patch.object(
            client, "_sign_request", side_effect=("mock-one", "mock-two")
        ) as sign:
            clock.time.side_effect = [10, 12]
            assert await client.get_positions(cursor="page2") == {
                "market_positions": [],
                "cursor": "",
            }
        assert [r.headers["KALSHI-ACCESS-TIMESTAMP"] for r in requests] == ["10000", "12000"]
        assert [r.headers["KALSHI-ACCESS-SIGNATURE"] for r in requests] == ["mock-one", "mock-two"]
        assert all(r.url.params["cursor"] == "page2" for r in requests)
        assert [c.args for c in sign.call_args_list] == [
            (stamp, "GET", "/trade-api/v2/portfolio/positions") for stamp in ("10000", "12000")
        ]
    finally:
        await client.close()
