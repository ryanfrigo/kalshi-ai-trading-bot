"""The feed is untrusted input. Use a fake socket, no account configuration or keys."""

import json
from unittest.mock import AsyncMock, Mock

import pytest

from kalshi_toolbox.clients.kalshi_ws import CHANNEL_ORDERBOOK_DELTA, KalshiWebSocket

PRIVATE = "fixture-private-text"


@pytest.fixture
def stream(monkeypatch):
    log = Mock()
    monkeypatch.setattr(KalshiWebSocket, "_load_private_key", lambda self: None)
    monkeypatch.setattr(KalshiWebSocket, "logger", log)
    ws = KalshiWebSocket(api_key="fictional", publish_to_event_bus=False)
    monkeypatch.setattr(KalshiWebSocket, "is_connected", True)
    ws._ws = AsyncMock()
    return ws


@pytest.mark.parametrize(
    "raw",
    [
        '{"type":"fill","msg":{"count_fp":"3.00","count_fp":"1.00"}}',
        '{"type":"trade","type":"ticker"}',
        '{"type":"orderbook_delta","msg":{"delta_fp":Infinity}}',
        '{"type":"ticker","msg":{"price":1e9999}}',
        '{"type":["fill"]}',
        '{"type":"subscribed","id":[],"msg":{"sid":12}}',
        '{"type":"unsubscribed","sid":{}}',
        '{"type":"subscribed","id":1,"msg":{"channel":[],"sid":1}}',
        '{"type":"trade","msg":"fixture-private-text"',
        '[{"reason":"fixture-private-text"}]',
        b"\xff\xff",
    ],
)
async def test_invalid_frames_never_reach_users_or_diagnostics(stream, raw):
    receive = AsyncMock()
    for register in (stream.on_ticker, stream.on_orderbook, stream.on_fill, stream.on_trade):
        register(receive)
    await stream.subscribe(["A"], [CHANNEL_ORDERBOOK_DELTA])
    await stream._dispatch(raw)
    receive.assert_not_awaited()
    assert PRIVATE not in repr(stream.logger.mock_calls)
    assert stream._sid_info == {}


@pytest.mark.parametrize("id_key", ["id", "sid"])
async def test_bool_never_claims_an_integer_ack_or_retires_a_subscription(stream, id_key):
    await stream.subscribe(["A"], [CHANNEL_ORDERBOOK_DELTA])
    ack = {"type": "subscribed", "id": 1, "msg": {"sid": 1, "channel": CHANNEL_ORDERBOOK_DELTA}}
    if id_key == "id":
        await stream._dispatch(json.dumps({**ack, "id": True}))
        assert not stream._sid_info
    await stream._dispatch(json.dumps(ack))
    await stream._dispatch(json.dumps({"type": "unsubscribed", "sid": True}))
    assert stream._sid_info == {1: (CHANNEL_ORDERBOOK_DELTA, {"A"})}


async def test_diagnostics_exclude_identifiers_errors_unknown_types_and_user_tracebacks(stream):
    await stream.subscribe([PRIVATE], [CHANNEL_ORDERBOOK_DELTA])
    await stream.unsubscribe([PRIVATE])
    await stream._dispatch(json.dumps({"type": PRIVATE}))
    stream.on_ticker(AsyncMock(side_effect=ValueError(PRIVATE)))
    await stream._dispatch('{"type":"ticker"}')
    stream._ws.send.side_effect = ValueError(PRIVATE)
    await stream._request_snapshot(1)
    stream._ws.close.side_effect = OSError(PRIVATE)
    await stream.close()
    calls = stream.logger.mock_calls
    assert PRIVATE not in repr(calls)
    assert all(not c.kwargs.get("exc_info") for c in calls)
    assert all("api_key_length" not in c.kwargs for c in calls)
