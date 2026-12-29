"""Behaviour tests for kalshi_toolbox/clients/kalshi_ws.py over a fake websocket transport.

No network, no real credentials: a throwaway RSA key is generated per test and
``websockets.connect`` is replaced with a fake that hands out scripted sockets.
"""

import asyncio
import base64
import hashlib
import json

import pytest
import websockets.exceptions
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from websockets.asyncio.server import serve

from kalshi_toolbox.clients import kalshi_ws
from kalshi_toolbox.clients.kalshi_ws import (
    CHANNEL_FILL,
    CHANNEL_ORDERBOOK_DELTA,
    CHANNEL_TICKER,
    CHANNEL_TRADE,
    WS_PATH,
    ConnectionState,
    KalshiWebSocket,
)
from kalshi_toolbox.events.event_bus import (
    EVENT_FILL_RECEIVED,
    EVENT_ORDERBOOK_UPDATE,
    EVENT_PRICE_UPDATE,
    EVENT_TRADE_EXECUTED,
    EventBus,
)

_REAL_SLEEP = asyncio.sleep


def _closed(code=1006, reason="gone"):
    # ConnectionClosed.code/.reason are read-only properties in websockets 16;
    # the client only reads them, so shadow them on a subclass.
    class _Closed(websockets.exceptions.ConnectionClosed):
        pass

    exc = _Closed(None, None)
    _Closed.code, _Closed.reason = code, reason
    return exc


class FakeWS:
    """Scripted socket: recv() pops from an inbox; exceptions in it are raised."""

    def __init__(self, inbox=()):
        self.inbox = asyncio.Queue()
        for item in inbox:
            self.inbox.put_nowait(item)
        self.sent = []
        self.closed = False
        self.close_raises = None

    async def recv(self):
        item = await self.inbox.get()
        if isinstance(item, BaseException):
            raise item
        return item

    async def send(self, data):
        self.sent.append(json.loads(data))

    async def close(self):
        self.closed = True
        if self.close_raises:
            raise self.close_raises
        # a real socket's pending recv() fails once closed
        self.inbox.put_nowait(_closed(1000, "bye"))


@pytest.fixture(scope="module")
def key_path(tmp_path_factory):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    p = tmp_path_factory.mktemp("key") / "throwaway_test_key.pem"
    p.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    p.with_suffix(".pub")  # path only; public key is derived in-test
    return str(p), key.public_key()


@pytest.fixture
def transport(monkeypatch):
    """Replace websockets.connect; ``transport.sockets`` is the queue of fakes
    handed out in order. An Exception instance in the queue is raised instead."""

    class T:
        sockets = []
        calls = []  # (url, headers)

    async def fake_connect(url, **kw):
        T.calls.append((url, kw.get("additional_headers")))
        nxt = T.sockets.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    T.sockets, T.calls = [], []
    monkeypatch.setattr(kalshi_ws.websockets, "connect", fake_connect)
    return T


@pytest.fixture
def ws(key_path):
    return KalshiWebSocket(api_key="TESTKEY", private_key_path=key_path[0])


@pytest.fixture
def bus():
    EventBus.reset_instance()
    yield EventBus.get_instance()
    EventBus.reset_instance()


@pytest.fixture
def delays(monkeypatch):
    """Record backoff sleeps without waiting."""
    rec = []

    async def fake_sleep(d, *a):
        rec.append(d)
        await _REAL_SLEEP(0)

    monkeypatch.setattr(kalshi_ws.asyncio, "sleep", fake_sleep)
    return rec


async def _connected(ws, transport, sock=None):
    sock = sock or FakeWS()
    transport.sockets.append(sock)
    await ws.connect()
    return sock


# ---------------------------------------------------------------- construction


def test_missing_key_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        KalshiWebSocket(api_key="k", private_key_path=str(tmp_path / "nope.pem"))


# ------------------------------------------------------------------------ auth


def test_auth_headers_have_the_three_kalshi_fields(ws):
    h = ws._build_auth_headers()
    assert set(h) == {"KALSHI-ACCESS-KEY", "KALSHI-ACCESS-TIMESTAMP", "KALSHI-ACCESS-SIGNATURE"}
    assert h["KALSHI-ACCESS-KEY"] == "TESTKEY"
    assert h["KALSHI-ACCESS-TIMESTAMP"].isdigit()
    assert len(h["KALSHI-ACCESS-TIMESTAMP"]) == 13  # epoch milliseconds


def test_signature_verifies_over_timestamp_get_and_ws_path(ws, key_path):
    h = ws._build_auth_headers()
    msg = (h["KALSHI-ACCESS-TIMESTAMP"] + "GET" + WS_PATH).encode()
    # raises InvalidSignature if the scheme (RSA-PSS/SHA256, digest-length salt) drifts
    key_path[1].verify(
        base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"]),
        msg,
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
        hashes.SHA256(),
    )


def test_sign_uppercases_method(ws, key_path):
    sig = ws._sign("123", "get", "/x")
    key_path[1].verify(
        base64.b64decode(sig),
        b"123GET/x",
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
        hashes.SHA256(),
    )


# ------------------------------------------------------------------ connection


async def test_connect_uses_wss_url_and_sends_auth_headers(ws, transport):
    await _connected(ws, transport)
    url, headers = transport.calls[0]
    assert url.startswith("wss://") and url.endswith(WS_PATH)
    assert headers["KALSHI-ACCESS-KEY"] == "TESTKEY"
    assert ws.state is ConnectionState.CONNECTED and ws.is_connected


async def test_connect_failure_resets_state_and_propagates(ws, transport):
    transport.sockets.append(OSError("refused"))
    with pytest.raises(OSError):
        await ws.connect()
    assert ws.state is ConnectionState.DISCONNECTED


async def test_connect_when_already_connected_is_a_noop(ws, transport):
    await _connected(ws, transport)
    await ws.connect()
    assert len(transport.calls) == 1


async def test_run_requires_connect_first(ws):
    with pytest.raises(RuntimeError):
        await ws.run()


# ------------------------------------------------------------------- subscribe


async def test_subscribe_message_format_and_incrementing_ids(ws, transport):
    sock = await _connected(ws, transport)
    await ws.subscribe(["MKT-A", "MKT-B"], [CHANNEL_TRADE, CHANNEL_FILL])
    await ws.subscribe(["MKT-C"])
    assert sock.sent[0] == {
        "id": 1,
        "cmd": "subscribe",
        "params": {"channels": [CHANNEL_TRADE, CHANNEL_FILL], "market_tickers": ["MKT-A", "MKT-B"]},
    }
    assert sock.sent[1]["id"] == 2
    # default channels
    assert sock.sent[1]["params"]["channels"] == [CHANNEL_ORDERBOOK_DELTA, CHANNEL_TICKER]


async def test_subscribe_rejects_unknown_channel_without_sending(ws, transport):
    sock = await _connected(ws, transport)
    with pytest.raises(ValueError):
        await ws.subscribe(["MKT"], ["bogus"])
    assert sock.sent == []
    assert ws._sub_state.tickers == set()


async def test_subscribe_requires_connection(ws):
    with pytest.raises(RuntimeError):
        await ws.subscribe(["MKT"])


async def test_unsubscribe_message_and_tracking(ws, transport):
    sock = await _connected(ws, transport)
    await ws.subscribe(["A", "B"], [CHANNEL_TICKER])
    await ws.unsubscribe(["A"])
    msg = sock.sent[-1]
    assert msg["cmd"] == "unsubscribe"
    assert msg["params"] == {"channels": [CHANNEL_TICKER], "market_tickers": ["A"]}
    assert ws._sub_state.tickers == {"B"}


async def test_unsubscribe_when_disconnected_is_silent(ws):
    await ws.unsubscribe(["A"])  # must not raise


# -------------------------------------------------------------------- dispatch


@pytest.mark.parametrize(
    "msg_type,register,event",
    [
        ("ticker", "on_ticker", EVENT_PRICE_UPDATE),
        ("orderbook_delta", "on_orderbook", EVENT_ORDERBOOK_UPDATE),
        ("orderbook_snapshot", "on_orderbook", EVENT_ORDERBOOK_UPDATE),
        ("trade", "on_trade", EVENT_TRADE_EXECUTED),
        ("fill", "on_fill", EVENT_FILL_RECEIVED),
    ],
)
async def test_each_channel_reaches_its_callback_and_the_event_bus(ws, bus, msg_type, register, event):
    got, bus_got = [], []

    async def cb(m):
        got.append(m)

    async def on_event(e):
        bus_got.append(e)

    getattr(ws, register)(cb)
    bus.subscribe(event, on_event)
    payload = {"type": msg_type, "msg": {"market_ticker": "MKT"}}
    await ws._dispatch(json.dumps(payload))
    assert got == [payload]
    assert len(bus_got) == 1 and bus_got[0].event_type == event and bus_got[0].data == payload


async def test_callbacks_are_channel_isolated(ws, bus):
    ticks, trades = [], []

    async def t(m):
        ticks.append(m)

    async def tr(m):
        trades.append(m)

    ws.on_ticker(t)
    ws.on_trade(tr)
    await ws._dispatch(json.dumps({"type": "ticker"}))
    assert len(ticks) == 1 and trades == []


def test_on_decorators_return_the_callback(ws):
    async def cb(m):
        pass

    assert ws.on_ticker(cb) is cb and ws.on_fill(cb) is cb


async def test_failing_callback_does_not_block_later_callbacks_or_bus(ws, bus):
    order, bus_got = [], []

    async def bad(m):
        raise RuntimeError("boom")

    async def good(m):
        order.append(m["type"])

    async def on_event(e):
        bus_got.append(e)

    ws.on_ticker(bad)
    ws.on_ticker(good)
    bus.subscribe(EVENT_PRICE_UPDATE, on_event)
    await ws._dispatch(json.dumps({"type": "ticker"}))
    assert order == ["ticker"] and len(bus_got) == 1


async def test_publish_to_event_bus_false_skips_bus(key_path, bus):
    w = KalshiWebSocket(api_key="k", private_key_path=key_path[0], publish_to_event_bus=False)
    seen = []

    async def on_event(e):
        seen.append(e)

    bus.subscribe(EVENT_PRICE_UPDATE, on_event)
    await w._dispatch(json.dumps({"type": "ticker"}))
    assert seen == []


@pytest.mark.parametrize("raw", ["not json", "", '{"type": "subscribed"}', '{"type": "error"}', "{}"])
async def test_garbage_and_control_messages_are_ignored(ws, bus, raw):
    seen = []

    async def cb(m):
        seen.append(m)

    for reg in (ws.on_ticker, ws.on_orderbook, ws.on_trade, ws.on_fill):
        reg(cb)
    await ws._dispatch(raw)
    assert seen == []


# --------------------------------------------------------------------- run loop


async def test_run_dispatches_socket_messages_then_close_stops_it(ws, transport, bus, delays):
    sock = await _connected(ws, transport, FakeWS([json.dumps({"type": "trade", "n": 1}), json.dumps({"type": "fill", "n": 2})]))
    got = []

    async def cb(m):
        got.append(m["n"])
        if len(got) == 2:
            await ws.close()

    ws.on_trade(cb)
    ws.on_fill(cb)
    await asyncio.wait_for(ws.run(), 5)
    assert got == [1, 2]
    assert sock.closed and ws.state is ConnectionState.DISCONNECTED
    assert len(transport.calls) == 1  # no reconnect after a requested close


async def test_close_is_clean_when_socket_close_raises(ws, transport):
    sock = await _connected(ws, transport)
    sock.close_raises = OSError("already dead")
    await ws.close()
    assert ws.state is ConnectionState.DISCONNECTED


async def test_close_without_connect_is_safe(ws):
    await ws.close()
    assert ws.state is ConnectionState.DISCONNECTED


async def test_async_context_manager_connects_and_closes(ws, transport):
    sock = FakeWS()
    transport.sockets.append(sock)
    async with ws as w:
        assert w is ws and ws.is_connected
    assert sock.closed and ws.state is ConnectionState.DISCONNECTED


@pytest.fixture
def fast_keepalive(monkeypatch):
    monkeypatch.setattr(kalshi_ws, "_PING_INTERVAL_S", 0.05)
    monkeypatch.setattr(kalshi_ws, "_PING_TIMEOUT_S", 0.5, raising=False)
    monkeypatch.setattr(kalshi_ws, "_INITIAL_BACKOFF_S", 0.01)


async def test_connection_that_stops_answering_pings_is_replaced(ws, monkeypatch, fast_keepalive):
    """Real websockets client against a loopback peer that never sends a pong."""
    handshakes = []
    reconnected = asyncio.Event()

    async def mute_peer(reader, writer):
        request = (await reader.readuntil(b"\r\n\r\n")).decode()
        key = next(line.split(": ")[1] for line in request.split("\r\n") if line.lower().startswith("sec-websocket-key"))
        accept = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest())
        writer.write(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                     b"Sec-WebSocket-Accept: " + accept + b"\r\n\r\n")
        handshakes.append(1)
        if len(handshakes) == 2:
            reconnected.set()
        while data := await reader.read(1024):
            if data[0] == 0x88:  # close frame: drop the TCP connection, still without a pong
                break
        writer.close()

    server = await asyncio.start_server(mute_peer, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    monkeypatch.setattr(kalshi_ws.settings.api, "kalshi_base_url", f"http://127.0.0.1:{port}")
    await ws.connect()
    task = asyncio.create_task(ws.run())
    try:
        await asyncio.wait_for(reconnected.wait(), 4)
    finally:
        await ws.close()
        await asyncio.wait_for(task, 5)
        server.close()


async def test_connection_that_answers_pings_is_kept(ws, monkeypatch, fast_keepalive):
    connections = []

    async def peer(conn):
        connections.append(conn)
        await conn.wait_closed()

    async with serve(peer, "127.0.0.1", 0, ping_interval=None) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(kalshi_ws.settings.api, "kalshi_base_url", f"http://127.0.0.1:{port}")
        await ws.connect()
        task = asyncio.create_task(ws.run())
        await _REAL_SLEEP(1.0)  # longer than one ping interval plus the pong timeout
        assert ws.is_connected and len(connections) == 1
        await ws.close()
        await asyncio.wait_for(task, 5)


async def test_slow_callback_with_a_backlog_keeps_the_connection(ws, monkeypatch, fast_keepalive):
    """The library must keep reading pongs while callbacks work through a backlog."""
    connections, got, done = [], [], asyncio.Event()
    total = 60

    async def peer(conn):
        connections.append(conn)
        for n in range(total):
            await conn.send(json.dumps({"type": "ticker", "n": n}))
        await conn.wait_closed()

    async def slow(msg):
        await _REAL_SLEEP(0.03)
        got.append(msg["n"])
        if len(got) == total:
            done.set()

    ws.on_ticker(slow)
    async with serve(peer, "127.0.0.1", 0, ping_interval=None) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(kalshi_ws.settings.api, "kalshi_base_url", f"http://127.0.0.1:{port}")
        await ws.connect()
        task = asyncio.create_task(ws.run())
        await asyncio.wait_for(done.wait(), 15)
        assert got == list(range(total)) and len(connections) == 1
        await ws.close()
        await asyncio.wait_for(task, 5)


# ------------------------------------------------------------------- reconnect


async def test_unexpected_disconnect_reconnects_and_resubscribes(ws, transport, bus, delays):
    first = await _connected(ws, transport, FakeWS())
    await ws.subscribe(["A", "B"], [CHANNEL_TICKER])
    second = FakeWS([json.dumps({"type": "ticker", "n": 7})])
    transport.sockets.append(second)
    got = []

    async def cb(m):
        got.append(m["n"])
        await ws.close()

    ws.on_ticker(cb)
    first.inbox.put_nowait(_closed())
    await asyncio.wait_for(ws.run(), 5)

    assert got == [7]  # message from the NEW socket was delivered
    assert len(transport.calls) == 2
    resub = second.sent[0]
    assert resub["cmd"] == "subscribe"
    assert resub["params"]["channels"] == [CHANNEL_TICKER]
    assert sorted(resub["params"]["market_tickers"]) == ["A", "B"]


async def test_reconnect_does_not_resubscribe_when_nothing_was_subscribed(ws, transport, delays):
    first = await _connected(ws, transport, FakeWS())
    second = FakeWS([json.dumps({"type": "ticker"})])
    transport.sockets.append(second)

    async def cb(m):
        await ws.close()

    ws.on_ticker(cb)
    first.inbox.put_nowait(_closed())
    await asyncio.wait_for(ws.run(), 5)
    assert second.sent == []


async def test_reconnect_backoff_doubles_and_caps(ws, transport, delays):
    first = await _connected(ws, transport, FakeWS())
    # 8 failures then success; backoff must go 1,2,4,...,capped at 60
    transport.sockets.extend([OSError("down")] * 8)
    final = FakeWS([json.dumps({"type": "ticker"})])
    transport.sockets.append(final)

    async def cb(m):
        await ws.close()

    ws.on_ticker(cb)
    first.inbox.put_nowait(_closed())
    await asyncio.wait_for(ws.run(), 5)
    assert delays == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]


async def test_close_during_backoff_stops_reconnecting(ws, transport, delays, monkeypatch):
    first = await _connected(ws, transport, FakeWS())
    transport.sockets.extend([OSError("down")] * 50)

    real = kalshi_ws.asyncio.sleep

    async def sleep_then_close(d, *a):
        if d == 2.0:  # second backoff
            await ws.close()
        await real(d, *a)

    monkeypatch.setattr(kalshi_ws.asyncio, "sleep", sleep_then_close)
    first.inbox.put_nowait(_closed())
    await asyncio.wait_for(ws.run(), 5)
    assert len(transport.calls) <= 3
    assert ws.state is ConnectionState.DISCONNECTED


async def test_closed_by_us_does_not_reconnect(ws, transport, delays):
    sock = await _connected(ws, transport)
    task = asyncio.create_task(ws.run())
    await _REAL_SLEEP(0.01)
    await ws.close()
    await asyncio.wait_for(task, 5)
    assert sock.closed and len(transport.calls) == 1


async def test_unexpected_exception_in_loop_triggers_reconnect(ws, transport, delays):
    first = await _connected(ws, transport, FakeWS())
    second = FakeWS([json.dumps({"type": "ticker"})])
    transport.sockets.append(second)

    async def cb(m):
        await ws.close()

    ws.on_ticker(cb)
    first.inbox.put_nowait(RuntimeError("socket exploded"))
    await asyncio.wait_for(ws.run(), 5)
    assert len(transport.calls) == 2


async def test_reconnect_moves_on_when_the_new_socket_drops_during_resubscribe(ws, transport, delays):
    first = await _connected(ws, transport, FakeWS())
    await ws.subscribe(["A"], [CHANNEL_TICKER])
    dead, healthy = FakeWS(), FakeWS([json.dumps({"type": "ticker"})])
    states = []

    async def drop(data):
        if len(delays) > 5:
            await ws.close()  # stop the endless retry so a regression fails instead of hanging
        raise _closed()

    async def dead_close():
        dead.closed = True
        states.append(ws.state)
        raise OSError("already dead")

    dead.send, dead.close = drop, dead_close
    transport.sockets.extend([dead, healthy])

    async def cb(m):
        await ws.close()

    ws.on_ticker(cb)
    first.inbox.put_nowait(_closed())
    await asyncio.wait_for(ws.run(), 5)
    assert len(transport.calls) == 3
    assert delays == [1.0]
    assert healthy.sent[0]["params"]["market_tickers"] == ["A"]
    assert dead.closed and states == [ConnectionState.RECONNECTING]


async def test_close_during_failed_resubscribe_is_not_overwritten(ws, transport, delays):
    first = await _connected(ws, transport, FakeWS())
    await ws.subscribe(["A"], [CHANNEL_TICKER])
    second = FakeWS()

    async def close_then_drop(data):
        await ws.close()
        raise _closed()

    second.send = close_then_drop
    transport.sockets.append(second)
    first.inbox.put_nowait(_closed())
    await asyncio.wait_for(ws.run(), 5)
    assert ws.state is ConnectionState.DISCONNECTED
    assert len(transport.calls) == 2


async def test_close_during_reconnect_handshake_closes_the_new_socket(ws, transport, delays, monkeypatch):
    first = await _connected(ws, transport, FakeWS())
    await ws.subscribe(["A"], [CHANNEL_TICKER])
    late = FakeWS()

    async def slow_connect(url, **kw):
        await ws.close()  # the caller closes while the handshake is in flight
        return late

    monkeypatch.setattr(kalshi_ws.websockets, "connect", slow_connect)
    first.inbox.put_nowait(_closed())
    await asyncio.wait_for(ws.run(), 5)
    assert late.closed and late.sent == []
    assert ws.state is ConnectionState.DISCONNECTED


# ------------------------------------------------- sequence gaps / resubscribe


def _ob(kind, sid, seq):
    return json.dumps({"type": kind, "sid": sid, "seq": seq, "msg": {}})


async def _collecting(ws):
    got = []

    async def cb(m):
        got.append((m["sid"], m["seq"], m["type"]))

    ws.on_orderbook(cb)
    return got


async def test_in_order_sequence_passes_through_without_resync(ws, transport):
    sock = await _connected(ws, transport)
    got = await _collecting(ws)
    for kind, seq in [("orderbook_snapshot", 1), ("orderbook_delta", 2), ("orderbook_delta", 3)]:
        await ws._dispatch(_ob(kind, 7, seq))
    assert [g[1] for g in got] == [1, 2, 3]
    assert sock.sent == []


async def test_sequence_gap_drops_message_and_requests_snapshot(ws, transport):
    sock = await _connected(ws, transport)
    got = await _collecting(ws)
    await ws._dispatch(_ob("orderbook_snapshot", 7, 1))
    await ws._dispatch(_ob("orderbook_delta", 7, 4))  # 2, 3 missing
    assert [g[1] for g in got] == [1]
    assert len(sock.sent) == 1
    assert sock.sent[0]["cmd"] == "update_subscription"
    assert sock.sent[0]["params"] == {"sid": 7, "action": "get_snapshot"}


async def test_deltas_stay_dropped_until_snapshot_then_resume(ws, transport):
    sock = await _connected(ws, transport)
    got = await _collecting(ws)
    await ws._dispatch(_ob("orderbook_snapshot", 7, 1))
    await ws._dispatch(_ob("orderbook_delta", 7, 4))
    await ws._dispatch(_ob("orderbook_delta", 7, 5))  # still stale: no 2nd request
    assert len(sock.sent) == 1
    await ws._dispatch(_ob("orderbook_snapshot", 7, 6))
    await ws._dispatch(_ob("orderbook_delta", 7, 7))
    assert [g[1] for g in got] == [1, 6, 7]


async def test_gap_warning_is_logged(ws, transport, monkeypatch):
    from unittest.mock import MagicMock

    await _connected(ws, transport)
    await ws._dispatch(_ob("orderbook_snapshot", 7, 1))
    log = MagicMock()
    monkeypatch.setattr(type(ws), "logger", log, raising=False)
    await ws._dispatch(_ob("orderbook_delta", 7, 9))
    assert any(c.args and "gap" in c.args[0].lower() for c in log.warning.call_args_list)


async def test_duplicate_and_old_seq_are_dropped(ws, transport):
    sock = await _connected(ws, transport)
    got = await _collecting(ws)
    for seq in (1, 2, 2, 1, 3):
        await ws._dispatch(_ob("orderbook_delta", 7, seq))
    assert [g[1] for g in got] == [1, 2, 3]
    assert sock.sent == []  # duplicates are not gaps


async def test_seq_is_tracked_per_sid(ws, transport):
    sock = await _connected(ws, transport)
    got = await _collecting(ws)
    for sid, seq in [(1, 1), (2, 5), (1, 2), (2, 6), (1, 3)]:
        await ws._dispatch(_ob("orderbook_delta", sid, seq))
    assert got == [(1, 1, "orderbook_delta"), (2, 5, "orderbook_delta"), (1, 2, "orderbook_delta"),
                   (2, 6, "orderbook_delta"), (1, 3, "orderbook_delta")]
    assert sock.sent == []
    await ws._dispatch(_ob("orderbook_delta", 2, 9))  # gap on sid 2 only
    assert sock.sent[-1]["params"]["sid"] == 2
    await ws._dispatch(_ob("orderbook_delta", 1, 4))  # sid 1 unaffected
    assert got[-1] == (1, 4, "orderbook_delta")


async def test_failed_snapshot_request_is_retried_on_next_message(ws, transport):
    sock = await _connected(ws, transport)
    got = await _collecting(ws)
    await ws._dispatch(_ob("orderbook_delta", 7, 1))
    real_send, calls = sock.send, {"n": 0}

    async def flaky(data):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("send failed")
        await real_send(data)

    sock.send = flaky
    await ws._dispatch(_ob("orderbook_delta", 7, 5))
    await ws._dispatch(_ob("orderbook_delta", 7, 6))
    assert [g[1] for g in got] == [1]
    assert len(sock.sent) == 1 and sock.sent[0]["params"]["action"] == "get_snapshot"


async def test_messages_without_sid_or_seq_pass_through(ws, transport):
    await _connected(ws, transport)
    got = []

    async def cb(m):
        got.append(m)

    ws.on_ticker(cb)
    for m in ({"type": "ticker"}, {"type": "ticker", "sid": 1}, {"type": "ticker", "sid": 1, "seq": "x"},
              {"type": "ticker", "sid": 1, "seq": True}):
        await ws._dispatch(json.dumps(m))
    assert len(got) == 4


async def test_reconnect_resets_sequence_state(ws, transport, delays):
    first = await _connected(ws, transport, FakeWS())
    second = FakeWS([_ob("orderbook_delta", 1, 1)])  # new connection restarts seq at 1
    transport.sockets.append(second)
    got = await _collecting(ws)

    async def cb(m):
        await ws.close()

    await ws._dispatch(_ob("orderbook_delta", 1, 5))
    ws.on_orderbook(cb)
    first.inbox.put_nowait(_closed())
    await asyncio.wait_for(ws.run(), 5)
    assert [g[1] for g in got] == [5, 1]
    assert second.sent == []


async def test_reconnect_restores_exactly_the_prior_subscriptions(ws, transport, delays):
    first = await _connected(ws, transport, FakeWS())
    await ws.subscribe(["A"], [CHANNEL_TICKER])
    await ws.subscribe(["B"], [CHANNEL_TRADE, CHANNEL_ORDERBOOK_DELTA])
    second = FakeWS([json.dumps({"type": "ticker"})])
    transport.sockets.append(second)

    async def cb(m):
        await ws.close()

    ws.on_ticker(cb)
    first.inbox.put_nowait(_closed())
    await asyncio.wait_for(ws.run(), 5)

    restored = {(c, t) for m in second.sent for c in m["params"]["channels"] for t in m["params"]["market_tickers"]}
    assert restored == {(CHANNEL_TICKER, "A"), (CHANNEL_TRADE, "B"), (CHANNEL_ORDERBOOK_DELTA, "B")}
    assert all(m["cmd"] == "subscribe" for m in second.sent)


async def test_reconnect_does_not_restore_unsubscribed_tickers(ws, transport, delays):
    first = await _connected(ws, transport, FakeWS())
    await ws.subscribe(["A", "B"], [CHANNEL_TICKER])
    await ws.unsubscribe(["A"])
    second = FakeWS([json.dumps({"type": "ticker"})])
    transport.sockets.append(second)

    async def cb(m):
        await ws.close()

    ws.on_ticker(cb)
    first.inbox.put_nowait(_closed())
    await asyncio.wait_for(ws.run(), 5)
    assert [m["params"]["market_tickers"] for m in second.sent] == [["B"]]


def _ack(msg_id, channel, sid):
    return json.dumps({"id": msg_id, "type": "subscribed", "msg": {"channel": channel, "sid": sid}})


@pytest.fixture
def clock(monkeypatch):
    t = {"now": 1000.0}
    monkeypatch.setattr(kalshi_ws, "_now", lambda: t["now"])
    return t


async def _gapped(ws, transport, sid=7):
    """Connected, subscribed to A on orderbook_delta (acked as ``sid``), then a gap."""
    sock = await _connected(ws, transport)
    await ws.subscribe(["A"], [CHANNEL_ORDERBOOK_DELTA])
    await ws._dispatch(_ack(sock.sent[-1]["id"], CHANNEL_ORDERBOOK_DELTA, sid))
    await ws._dispatch(_ob("orderbook_snapshot", sid, 1))
    await ws._dispatch(_ob("orderbook_delta", sid, 5))  # gap -> get_snapshot sent
    return sock


async def test_snapshot_in_time_means_no_fallback(ws, transport, clock):
    sock = await _gapped(ws, transport)
    clock["now"] += 4.9
    await ws._dispatch(_ob("orderbook_snapshot", 7, 6))
    clock["now"] += 60
    await ws._dispatch(_ob("orderbook_delta", 7, 7))
    await ws._check_snapshot_timeouts()
    assert [m["cmd"] for m in sock.sent[1:]] == ["update_subscription"]


async def test_snapshot_timeout_unsubscribes_then_resubscribes_and_tracks_new_sid(ws, transport, clock):
    sock = await _gapped(ws, transport)
    got = await _collecting(ws)
    clock["now"] += 5.0
    await ws._dispatch(_ob("orderbook_delta", 7, 6))  # message for the sid triggers the check
    assert sock.sent[-1] == {"id": sock.sent[-1]["id"], "cmd": "unsubscribe", "params": {"sids": [7]}}
    n = len(sock.sent)
    await ws._dispatch(_ob("orderbook_delta", 7, 7))  # old sid stays dropped meanwhile
    assert len(sock.sent) == n and got == []
    # docs: wait for 'unsubscribed', then subscribe again
    await ws._dispatch(json.dumps({"type": "unsubscribed", "sid": 7, "seq": 8}))
    resub = sock.sent[-1]
    assert resub["cmd"] == "subscribe"
    assert resub["params"] == {"channels": [CHANNEL_ORDERBOOK_DELTA], "market_tickers": ["A"]}
    # new sid 9 gets its own baseline
    await ws._dispatch(_ack(resub["id"], CHANNEL_ORDERBOOK_DELTA, 9))
    await ws._dispatch(_ob("orderbook_snapshot", 9, 1))
    await ws._dispatch(_ob("orderbook_delta", 9, 2))
    assert [(g[0], g[1]) for g in got] == [(9, 1), (9, 2)]
    await ws._dispatch(_ob("orderbook_delta", 9, 5))  # gap on the NEW sid is detected
    assert sock.sent[-1]["params"] == {"sid": 9, "market_tickers": ["A"], "action": "get_snapshot"}


async def test_fallback_fires_only_once_per_gap(ws, transport, clock):
    sock = await _gapped(ws, transport)
    clock["now"] += 6
    for seq in (6, 7, 8):
        await ws._dispatch(_ob("orderbook_delta", 7, seq))
    await ws._check_snapshot_timeouts()
    clock["now"] += 1
    await ws._check_snapshot_timeouts()
    assert [m["cmd"] for m in sock.sent].count("unsubscribe") == 1


async def test_no_repeat_fallback_after_resubscribe_completes(ws, transport, clock):
    sock = await _gapped(ws, transport)
    clock["now"] += 5
    await ws._check_snapshot_timeouts()
    await ws._dispatch(json.dumps({"type": "unsubscribed", "sid": 7, "seq": 8}))
    n = len(sock.sent)
    assert ws._awaiting_snapshot == {}
    clock["now"] += 30
    await ws._check_snapshot_timeouts()
    await ws._check_snapshot_timeouts()
    assert len(sock.sent) == n


async def test_missing_unsubscribed_ack_resubscribes_after_timeout(ws, transport, clock):
    sock = await _gapped(ws, transport)
    clock["now"] += 5
    await ws._check_snapshot_timeouts()
    assert sock.sent[-1]["cmd"] == "unsubscribe"
    clock["now"] += 5
    await ws._check_snapshot_timeouts()
    assert sock.sent[-1]["cmd"] == "subscribe"


async def test_run_loop_checks_timeout_without_traffic(ws, transport, clock, delays):
    sock = await _gapped(ws, transport)
    clock["now"] += 6
    task = asyncio.create_task(ws.run())
    await _REAL_SLEEP(0.05)
    assert sock.sent[-1]["cmd"] == "unsubscribe"
    await ws.close()
    await asyncio.wait_for(task, 5)


async def test_subscribed_acks_map_channels_to_sids(ws, transport):
    sock = await _connected(ws, transport)
    await ws.subscribe(["A", "B"], [CHANNEL_TICKER, CHANNEL_TRADE])
    mid = sock.sent[-1]["id"]
    await ws._dispatch(_ack(mid, CHANNEL_TICKER, 3))
    await ws._dispatch(_ack(mid, CHANNEL_TRADE, 4))
    assert ws._sid_info == {3: (CHANNEL_TICKER, {"A", "B"}), 4: (CHANNEL_TRADE, {"A", "B"})}
    assert ws._pending_acks == {}


async def test_unsubscribe_all_tickers_of_a_sid_sends_sids(ws, transport):
    sock = await _connected(ws, transport)
    await ws.subscribe(["A", "B"], [CHANNEL_TICKER, CHANNEL_TRADE])
    mid = sock.sent[-1]["id"]
    await ws._dispatch(_ack(mid, CHANNEL_TICKER, 3))
    await ws._dispatch(_ack(mid, CHANNEL_TRADE, 4))
    await ws.unsubscribe(["A", "B"])
    msgs = sock.sent[1:]
    assert len(msgs) == 1
    assert msgs[0]["cmd"] == "unsubscribe" and msgs[0]["params"] == {"sids": [3, 4]}
    assert ws._sid_info == {}


async def test_unsubscribe_some_tickers_trims_instead_of_dropping_the_sid(ws, transport):
    sock = await _connected(ws, transport)
    await ws.subscribe(["A", "B"], [CHANNEL_TICKER])
    await ws._dispatch(_ack(sock.sent[-1]["id"], CHANNEL_TICKER, 3))
    await ws.unsubscribe(["A"])
    msg = sock.sent[-1]
    assert msg["cmd"] == "update_subscription"
    assert msg["params"] == {"sid": 3, "market_tickers": ["A"], "action": "delete_markets"}
    assert ws._sid_info[3] == (CHANNEL_TICKER, {"B"})


def _ok(sid, seq, **msg):
    return json.dumps({"id": 99, "type": "ok", "sid": sid, "seq": seq, "msg": msg})


async def test_ok_reply_advances_the_sequence(ws, transport):
    sock = await _connected(ws, transport)
    got = await _collecting(ws)
    await ws._dispatch(_ob("orderbook_snapshot", 7, 1))
    await ws._dispatch(_ob("orderbook_delta", 7, 2))
    await ws._dispatch(_ok(7, 3))
    await ws._dispatch(_ob("orderbook_delta", 7, 4))
    await ws._dispatch(_ob("orderbook_delta", 7, 5))
    assert [g[1] for g in got] == [1, 2, 4, 5]
    assert sock.sent == []


async def test_ok_reply_does_not_hide_a_gap_or_end_a_resync(ws, transport):
    sock = await _connected(ws, transport)
    got = await _collecting(ws)
    await ws._dispatch(_ob("orderbook_snapshot", 7, 1))
    await ws._dispatch(_ok(7, 3))  # 2 was lost
    await ws._dispatch(_ob("orderbook_delta", 7, 4))
    assert sock.sent[-1]["params"] == {"sid": 7, "action": "get_snapshot"}
    await ws._dispatch(_ok(7, 2))
    await ws._dispatch(_ob("orderbook_delta", 7, 3))  # still waiting for the snapshot
    assert [g[1] for g in got] == [1]


async def test_sequenced_error_reply_does_not_open_a_gap(ws, transport):
    """Kalshi documents ``seq`` on subscription-scoped errors too."""
    sock = await _connected(ws, transport)
    got = await _collecting(ws)
    await ws._dispatch(_ob("orderbook_snapshot", 7, 1))
    await ws._dispatch(json.dumps({"type": "error", "sid": 7, "seq": 2, "msg": {"code": 27, "msg": "Too many requests"}}))
    await ws._dispatch(_ob("orderbook_delta", 7, 3))
    assert [g[1] for g in got] == [1, 3]
    assert sock.sent == []


async def test_overflow_error_still_forces_a_resync(ws, transport):
    sock = await _connected(ws, transport)
    got = await _collecting(ws)
    await ws._dispatch(_ob("orderbook_snapshot", 7, 1))
    await ws._dispatch(json.dumps({"type": "error", "sid": 7, "seq": 2, "msg": {"code": 25, "msg": "overflow"}}))
    await ws._dispatch(_ob("orderbook_delta", 7, 3))
    assert [g[1] for g in got] == [1]
    assert sock.sent[-1]["params"]["action"] == "get_snapshot"


async def test_ok_without_a_baseline_or_sid_is_ignored(ws, transport):
    await _connected(ws, transport)
    await ws._dispatch(_ok(7, 3, market_tickers=["A"]))
    await ws._dispatch(json.dumps({"type": "ok"}))
    await ws._dispatch(json.dumps({"type": "ok", "sid": [7], "seq": 1, "msg": None}))
    assert ws._last_seq == {} and ws._sid_info == {}


async def test_ok_reply_to_a_repeated_subscribe_records_the_new_tickers(ws, transport):
    sock = await _connected(ws, transport)
    await ws.subscribe(["A"], [CHANNEL_TICKER])
    await ws._dispatch(_ack(sock.sent[-1]["id"], CHANNEL_TICKER, 3))
    await ws.subscribe(["B"], [CHANNEL_TICKER])  # answered with ok, no second subscribed ack
    await ws._dispatch(json.dumps({"id": 2, "type": "ok", "sid": 3, "msg": {"market_tickers": ["A", "B"]}}))
    await ws.unsubscribe(["B"])
    assert sock.sent[-1]["cmd"] == "update_subscription"
    assert sock.sent[-1]["params"] == {"sid": 3, "market_tickers": ["B"], "action": "delete_markets"}


async def test_unsubscribe_unknown_sid_keeps_legacy_message_and_logs(ws, transport, monkeypatch):
    from unittest.mock import MagicMock

    sock = await _connected(ws, transport)
    await ws.subscribe(["A", "B"], [CHANNEL_TICKER])  # never acked
    log = MagicMock()
    monkeypatch.setattr(type(ws), "logger", log, raising=False)
    await ws.unsubscribe(["A"])
    assert sock.sent[-1]["params"] == {"channels": [CHANNEL_TICKER], "market_tickers": ["A"]}
    assert log.warning.called


async def test_unsubscribe_mixes_known_and_unknown(ws, transport):
    sock = await _connected(ws, transport)
    await ws.subscribe(["A"], [CHANNEL_TICKER])
    await ws._dispatch(_ack(sock.sent[-1]["id"], CHANNEL_TICKER, 3))
    await ws.subscribe(["B"], [CHANNEL_TRADE])  # unacked
    await ws.unsubscribe(["A", "B"])
    cmds = [(m["cmd"], m["params"]) for m in sock.sent[2:]]
    assert cmds[0] == ("unsubscribe", {"sids": [3]})
    assert cmds[1][0] == "unsubscribe" and cmds[1][1]["market_tickers"] == ["B"]


async def test_valid_json_non_object_frame_does_not_drop_the_connection(ws, transport, delays):
    await _connected(ws, transport, FakeWS(["[1, 2, 3]", json.dumps({"type": "ticker"})]))
    transport.sockets.append(FakeWS([json.dumps({"type": "ticker"})]))  # only reached by a (wrong) reconnect

    async def cb(m):
        await ws.close()

    ws.on_ticker(cb)
    await asyncio.wait_for(ws.run(), 5)
    assert len(transport.calls) == 1


async def test_event_bus_failure_does_not_drop_the_connection(ws, transport, bus, delays, monkeypatch):
    await _connected(ws, transport, FakeWS([json.dumps({"type": "ticker"}), json.dumps({"type": "trade"})]))
    transport.sockets.append(FakeWS([json.dumps({"type": "trade"})]))  # only reached by a (wrong) reconnect
    published = []

    async def flaky_publish(event_type, data):
        published.append(event_type)
        if len(published) == 1:
            raise RuntimeError("bus down")

    monkeypatch.setattr(bus, "publish", flaky_publish)

    async def cb(m):
        await ws.close()

    ws.on_trade(cb)  # ticker does not close; only the second frame does
    await asyncio.wait_for(ws.run(), 5)
    assert len(transport.calls) == 1


async def test_cancellation_during_bus_publish_propagates(ws, bus, monkeypatch):
    """The bus guard must contain errors, not cancellation: a CancelledError
    raised inside publish has to escape _dispatch so task.cancel() still works."""

    async def cancelled(event_type, data):
        raise asyncio.CancelledError()

    monkeypatch.setattr(bus, "publish", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await ws._dispatch(json.dumps({"type": "ticker"}))


def test_ws_auth_headers_verify_for_an_ed25519_key(tmp_path):
    # Kalshi's default key type. The WebSocket handshake signs with the same helper as REST.
    from cryptography.hazmat.primitives.asymmetric import ed25519

    key = ed25519.Ed25519PrivateKey.generate()
    p = tmp_path / "ed_test_key.pem"
    p.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    client = KalshiWebSocket(api_key="test-dummy-key-id", private_key_path=str(p))
    h = client._build_auth_headers()
    msg = (h["KALSHI-ACCESS-TIMESTAMP"] + "GET" + WS_PATH).encode()
    key.public_key().verify(base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"]), msg)
