"""Resource ownership on connection races, cancellation and failed subscriptions."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from kalshi_toolbox.clients import kalshi_ws as api
from tests.test_kalshi_ws import FakeWS


@pytest.fixture
def stream(monkeypatch):
    monkeypatch.setattr(api.KalshiWebSocket, "_load_private_key", lambda _: None)
    monkeypatch.setattr(api.KalshiWebSocket, "_build_auth_headers", lambda _: {})
    monkeypatch.setattr(api.KalshiWebSocket, "logger", Mock())
    return api.KalshiWebSocket(api_key="fictional", publish_to_event_bus=False)


@pytest.mark.parametrize("reopen", [False, True])
async def test_late_handshake_cannot_undo_close_or_replace_a_newer_connection(
    stream, monkeypatch, reopen
):
    started = asyncio.Event()
    release = asyncio.Event()
    old, new = FakeWS(), FakeWS()

    async def connect(*args, **kwargs):
        if started.is_set():
            return new
        started.set()
        await release.wait()
        return old

    monkeypatch.setattr(api.websockets, "connect", connect)
    opening = asyncio.create_task(stream.connect())
    await asyncio.wait_for(started.wait(), 5)
    await stream.close()
    if reopen:
        await stream.connect()
    release.set()
    await asyncio.wait_for(opening, 5)
    try:
        assert old.closed
        assert stream.is_connected is reopen
        if reopen:
            assert stream._ws is new and not new.closed
    finally:
        await stream.close()


@pytest.mark.parametrize("error", [ValueError(), asyncio.CancelledError()])
async def test_handshake_failure_releases_connecting_state(stream, monkeypatch, error):
    if isinstance(error, ValueError):
        monkeypatch.setattr(stream, "_build_auth_headers", Mock(side_effect=error))
    else:
        monkeypatch.setattr(api.websockets, "connect", AsyncMock(side_effect=error))
    with pytest.raises(type(error)):
        await stream.connect()
    assert stream.state is api.ConnectionState.DISCONNECTED


async def test_run_cancellation_closes_socket_and_invalidates_sequence(stream, monkeypatch):
    sock = FakeWS()
    monkeypatch.setattr(api.websockets, "connect", AsyncMock(return_value=sock))
    await stream.connect()
    await stream.subscribe(["A"], [api.CHANNEL_ORDERBOOK_DELTA])
    await stream._dispatch(
        json.dumps({"type": "subscribed", "id": 1, "msg": {"sid": 7, "channel": "orderbook_delta"}})
    )
    await stream._dispatch(
        json.dumps(
            {
                "type": "orderbook_snapshot",
                "sid": 7,
                "seq": 1,
                "msg": {"market_ticker": "A", "yes_dollars_fp": [], "no_dollars_fp": []},
            }
        )
    )
    assert stream.book_in_sequence("A")
    reader = asyncio.create_task(stream.run())
    await asyncio.wait_for(sock.listening.wait(), 5)
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    assert sock.closed and not stream.is_connected and not stream._should_run
    assert not stream.book_in_sequence("A")


async def test_duplicate_read_loop_refused_without_disrupting_owner(stream, monkeypatch):
    sock = FakeWS()
    monkeypatch.setattr(api.websockets, "connect", AsyncMock(return_value=sock))
    await stream.connect()
    owner = asyncio.create_task(stream.run())
    await asyncio.wait_for(sock.listening.wait(), 5)
    try:
        with pytest.raises(RuntimeError, match="running"):
            await asyncio.wait_for(stream.run(), timeout=0.5)
        assert not owner.done() and stream.is_connected
    finally:
        await stream.close()
        await asyncio.wait_for(owner, 5)


async def test_failed_resubscribe_discards_connection_before_next_attempt(stream, monkeypatch):
    first, broken, healthy = FakeWS(), FakeWS(), FakeWS()
    broken.send = AsyncMock(side_effect=[OSError("cannot subscribe"), None])
    connector = AsyncMock(side_effect=[first, broken, healthy])
    monkeypatch.setattr(api.websockets, "connect", connector)
    monkeypatch.setattr(api, "_INITIAL_BACKOFF_S", 0)
    await stream.connect()
    await stream.subscribe(["A"], [api.CHANNEL_TICKER])
    stream._should_run = True
    try:
        await asyncio.wait_for(stream._reconnect(), 5)
        assert connector.await_count == 3 and stream._ws is healthy
        assert first.closed and broken.closed
        assert [m["params"]["market_tickers"] for m in healthy.sent] == [["A"]]
        assert list(stream._pending_acks) == [healthy.sent[0]["id"]]
    finally:
        await stream.close()


@pytest.mark.parametrize("ex", [OSError(), asyncio.CancelledError()])
async def test_failed_send_forgets_pending_ack(stream, monkeypatch, ex):
    sock = FakeWS()
    sock.send = AsyncMock(side_effect=ex)
    monkeypatch.setattr(api.websockets, "connect", AsyncMock(return_value=sock))
    await stream.connect()
    with pytest.raises(type(ex)):
        await stream.subscribe(["A"], [api.CHANNEL_ORDERBOOK_DELTA])
    assert not stream._pending_acks and not stream._sub_state.tickers
    await stream.close()


async def test_subscribe_finishing_after_close_cannot_repopulate_the_next_session(
    stream, monkeypatch
):
    old, new = FakeWS(), FakeWS()
    started, finish = asyncio.Event(), asyncio.Event()

    async def blocked(_):
        started.set()
        await finish.wait()

    old.send = blocked
    monkeypatch.setattr(api.websockets, "connect", AsyncMock(side_effect=[old, new]))
    await stream.connect()
    call = asyncio.create_task(stream.subscribe(["OLD"], [api.CHANNEL_TICKER]))
    await asyncio.wait_for(started.wait(), 5)
    await stream.close()
    await stream.connect()
    await stream.subscribe(["NEW"], [api.CHANNEL_TICKER])
    finish.set()
    with pytest.raises(RuntimeError, match="Connection changed"):
        await asyncio.wait_for(call, 5)
    assert stream._sub_state.tickers == {"NEW"}
    assert list(stream._pending_acks) == [new.sent[0]["id"]]
    await stream.close()


async def test_old_unsubscribe_cannot_remove_a_new_subscription_with_the_same_id(
    stream, monkeypatch
):
    old, new = FakeWS(), FakeWS()
    started, finish = asyncio.Event(), asyncio.Event()
    monkeypatch.setattr(api.websockets, "connect", AsyncMock(side_effect=[old, new]))

    async def subscribe(sock):
        await stream.connect()
        await stream.subscribe(["A"], [api.CHANNEL_TICKER])
        ack = {
            "id": sock.sent[-1]["id"],
            "type": "subscribed",
            "msg": {"channel": "ticker", "sid": 1},
        }
        await stream._dispatch(json.dumps(ack))

    async def blocked(_):
        started.set()
        await finish.wait()

    await subscribe(old)
    old.send = blocked
    removing = asyncio.create_task(stream.unsubscribe(["A"]))
    await asyncio.wait_for(started.wait(), 5)
    await stream.close()
    await subscribe(new)
    finish.set()
    with pytest.raises(RuntimeError, match="Connection changed"):
        await asyncio.wait_for(removing, 5)
    assert stream._sid_info == {1: ("ticker", {"A"})}
    assert stream._sub_state.tickers == {"A"}
    await stream.close()
