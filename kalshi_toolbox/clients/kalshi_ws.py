"""
Kalshi WebSocket client for real-time market data streaming.

Connects to the Kalshi WebSocket API with RSA PSS authentication, subscribes
to live channels (orderbook_delta, ticker, trade, fill), and dispatches
incoming messages to registered callbacks and/or the global EventBus.
"""

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set

import websockets
import websockets.exceptions
from cryptography.hazmat.primitives import serialization

from kalshi_toolbox.clients.book_sequence import BookSequence, Step
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.events.event_bus import (
    EVENT_FILL_RECEIVED,
    EVENT_ORDERBOOK_UPDATE,
    EVENT_PRICE_UPDATE,
    EVENT_TRADE_EXECUTED,
    EventBus,
)
from kalshi_toolbox.utils.logging_setup import TradingLoggerMixin
from kalshi_toolbox.utils.strict_json import exchange_object


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WS_PATH = "/trade-api/ws/v2"

# Channel names accepted by the Kalshi WebSocket API
CHANNEL_ORDERBOOK_DELTA = "orderbook_delta"
CHANNEL_TICKER = "ticker"
CHANNEL_TRADE = "trade"
CHANNEL_FILL = "fill"
ALL_CHANNELS = {CHANNEL_ORDERBOOK_DELTA, CHANNEL_TICKER, CHANNEL_TRADE, CHANNEL_FILL}

# Reconnect parameters
_INITIAL_BACKOFF_S = 1.0
_MAX_BACKOFF_S = 60.0
_BACKOFF_MULTIPLIER = 2.0

# A sid that has a sequence gap must receive an orderbook_snapshot within this
# long, else we unsubscribe and resubscribe it (and give the unsubscribe ack the
# same long to arrive).
_SNAPSHOT_TIMEOUT_S = 5.0
_RECV_TIMEOUT_S = 30.0


def _now() -> float:
    return time.monotonic()


# Keepalive interval
_PING_INTERVAL_S = 10.0


class ConnectionState(str, Enum):
    """WebSocket connection lifecycle states."""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    CLOSING = "closing"


# Type alias for user-facing message callbacks
MessageCallback = Callable[[Dict[str, Any]], Coroutine[Any, Any, None]]


@dataclass
class _SubscriptionState:
    """Tracks which tickers/channels are actively subscribed."""
    tickers: Set[str] = field(default_factory=set)
    channels: Set[str] = field(default_factory=set)
    # Exact (channel -> tickers) pairs, so a reconnect restores what was
    # subscribed rather than the tickers x channels cross product.
    by_channel: Dict[str, Set[str]] = field(default_factory=dict)


@dataclass
class _GapState:
    """A sid whose book is stale after a sequence gap, until a snapshot lands."""
    since: float
    requested: bool = False                  # get_snapshot request was sent
    unsubscribed_at: Optional[float] = None  # fallback unsubscribe was sent


class KalshiWebSocket(TradingLoggerMixin):
    """
    Authenticated WebSocket client for Kalshi real-time market data.

    Features:
        * RSA PSS authentication identical to the REST client.
        * Subscribe / unsubscribe to orderbook_delta, ticker, trade, fill channels.
        * Per-channel callback registration (``on_ticker``, ``on_orderbook``, etc.).
        * Automatic reconnection with exponential backoff.
        * Periodic ping/pong keepalive (every 10 s).
        * Graceful shutdown via ``close()``.
        * Publishes events to the global :class:`EventBus` for system-wide consumption.

    Example::

        ws = KalshiWebSocket()

        @ws.on_ticker
        async def handle_ticker(msg):
            print(msg)

        await ws.connect()
        await ws.subscribe(["AAPL-24"], [CHANNEL_TICKER])
        await ws.run()  # blocks until close() is called
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        private_key_path: Optional[str] = None,
        publish_to_event_bus: bool = True,
    ) -> None:
        """
        Initialize the WebSocket client.

        Args:
            api_key: Kalshi API key (defaults to ``settings.api.kalshi_api_key``).
            private_key_path: Path to the PEM-encoded RSA private key (defaults to
                ``$KALSHI_PRIVATE_KEY_PATH``, else ``kalshi_private_key.pem``, as the REST client).
            publish_to_event_bus: If True, every incoming message is also
                published to the global :class:`EventBus`.
        """
        self.api_key: str = api_key or settings.api.kalshi_api_key
        self.private_key_path: str = private_key_path or os.environ.get(
            "KALSHI_PRIVATE_KEY_PATH", "kalshi_private_key.pem"
        )
        self.publish_to_event_bus: bool = publish_to_event_bus

        self._private_key: Any = None
        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._state: ConnectionState = ConnectionState.DISCONNECTED
        self._should_run: bool = False
        self._reader_active = False
        self._generation = 0
        self._msg_id_counter: int = 0

        # Subscription tracking (for resubscription after reconnect)
        self._sub_state = _SubscriptionState()

        # Sequence tracking, per subscription id (sid). seq is only comparable
        # within one sid on one connection, so both are cleared on reconnect.
        self._books: Dict[int, BookSequence] = {}
        self._awaiting_snapshot: Dict[int, _GapState] = {}

        # sid bookkeeping from 'subscribed' acks: sid -> (channel, tickers), and
        # subscribe-command id -> (channels still awaiting their ack, tickers).
        self._sid_info: Dict[int, tuple] = {}
        self._pending_acks: Dict[int, tuple] = {}

        # Per-channel user callbacks
        self._callbacks: Dict[str, List[MessageCallback]] = {
            CHANNEL_TICKER: [],
            CHANNEL_ORDERBOOK_DELTA: [],
            CHANNEL_TRADE: [],
            CHANNEL_FILL: [],
        }

        # Load RSA private key on init
        self._load_private_key()

        self.logger.info(
            "KalshiWebSocket initialized",
            publish_to_event_bus=self.publish_to_event_bus,
        )

    # ------------------------------------------------------------------
    # Private key / signing (mirrors kalshi_client.py)
    # ------------------------------------------------------------------

    def _load_private_key(self) -> None:
        """Load the private key: the file if it exists, else KALSHI_PRIVATE_KEY."""
        from kalshi_toolbox.clients.kalshi_client import read_private_key_pem

        self._private_key = serialization.load_pem_private_key(
            read_private_key_pem(self.private_key_path), password=None
        )
        self.logger.info("Private key loaded for WebSocket auth")

    def _sign(self, timestamp: str, method: str, path: str) -> str:
        """
        Produce a base64-encoded signature (Ed25519 or RSA-PSS, by key type).

        The message format is ``timestamp + method + path`` matching the Kalshi
        REST authentication scheme.
        """
        from kalshi_toolbox.clients.kalshi_client import sign_text

        return sign_text(self._private_key, timestamp + method.upper() + path)

    def _build_auth_headers(self) -> Dict[str, str]:
        """Build the three authentication headers required by the WS endpoint."""
        timestamp = str(int(time.time() * 1000))
        signature = self._sign(timestamp, "GET", WS_PATH)
        return {
            "KALSHI-ACCESS-KEY": self.api_key,
            "KALSHI-ACCESS-TIMESTAMP": timestamp,
            "KALSHI-ACCESS-SIGNATURE": signature,
        }

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    @property
    def state(self) -> ConnectionState:
        """Current connection state."""
        return self._state

    @property
    def is_connected(self) -> bool:
        return self._state == ConnectionState.CONNECTED

    def _next_msg_id(self) -> int:
        self._msg_id_counter += 1
        return self._msg_id_counter

    async def connect(self) -> None:
        """
        Establish an authenticated WebSocket connection.

        Raises:
            Exception: If the connection or authentication handshake fails.
        """
        if self._state in (ConnectionState.CONNECTED, ConnectionState.CONNECTING):
            self.logger.warning("connect() called but already connected/connecting")
            return

        if self._state is ConnectionState.CLOSING or (self._reader_active and not self._should_run):
            raise RuntimeError("Wait for the WebSocket reader to stop before connecting")

        generation = self._generation
        self._state = ConnectionState.CONNECTING
        self.logger.info("Connecting to Kalshi WebSocket")
        try:
            base_url = settings.api.kalshi_base_url.replace("https://", "wss://").replace("http://", "ws://")
            ws_url = f"{base_url}{WS_PATH}"
            headers = self._build_auth_headers()
            socket = await websockets.connect(
                ws_url,
                additional_headers=headers,
                ping_interval=None,   # we handle pings ourselves
                ping_timeout=None,
                close_timeout=5,
            )
        except (Exception, asyncio.CancelledError):
            if generation == self._generation:
                self._state = ConnectionState.DISCONNECTED
            self.logger.error("WebSocket connection failed")
            raise
        if generation != self._generation:
            # A concurrent close won. Never replace a newer socket.
            await self._close_socket(socket)
            return
        self._ws = socket
        self._state = ConnectionState.CONNECTED
        self.logger.info("WebSocket connected")

    async def _close_socket(self, socket) -> None:
        try:
            await socket.close()
        except Exception:
            self.logger.warning("Error closing WebSocket")

    async def _release_transport(self) -> None:
        """Detach before yielding. Keep subscription intent through reconnects."""
        socket, self._ws = self._ws, None
        self._books.clear()
        self._awaiting_snapshot.clear()
        self._sid_info.clear()
        self._pending_acks.clear()
        if socket is not None:
            await self._close_socket(socket)

    async def _reconnect(self) -> None:
        """Reconnect with exponential backoff and resubscribe."""
        backoff = _INITIAL_BACKOFF_S
        self._state = ConnectionState.RECONNECTING
        await self._release_transport()

        while self._should_run:
            self.logger.info("Attempting reconnect", backoff_s=backoff)
            try:
                await self.connect()
                if not self._should_run:
                    return

                # Resubscribe to exactly the (channel, tickers) pairs that were
                # active, grouping channels that share the same ticker set.
                groups: Dict[tuple, List[str]] = {}
                for channel, tickers in self._sub_state.by_channel.items():
                    if tickers:
                        groups.setdefault(tuple(sorted(tickers)), []).append(channel)
                for tickers, channels in groups.items():
                    await self.subscribe(list(tickers), sorted(channels))
                self.logger.info("Reconnected and resubscribed successfully")
                return
            except Exception:
                if not self._should_run:
                    return
                self._state = ConnectionState.RECONNECTING
                await self._release_transport()
                self.logger.warning(
                    "Reconnect attempt failed",
                    next_backoff_s=min(backoff * _BACKOFF_MULTIPLIER, _MAX_BACKOFF_S),
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * _BACKOFF_MULTIPLIER, _MAX_BACKOFF_S)

        self.logger.info("Reconnect loop exited (should_run=False)")

    # ------------------------------------------------------------------
    # Subscribe / Unsubscribe
    # ------------------------------------------------------------------

    async def _send_control(self, message: dict) -> None:
        """Commit subscription changes only on the connection that sent the request."""
        socket = self._ws
        if socket is None or not self.is_connected:
            raise RuntimeError("WebSocket is not connected")
        await socket.send(json.dumps(message))
        if socket is not self._ws:
            raise RuntimeError("Connection changed during subscription")

    async def subscribe(
        self,
        tickers: List[str],
        channels: Optional[List[str]] = None,
    ) -> None:
        """
        Subscribe to real-time channels for the given market tickers.

        Args:
            tickers: List of market ticker strings.
            channels: Channels to subscribe to. Defaults to
                ``["orderbook_delta", "ticker"]``.
        """
        if not self.is_connected:
            raise RuntimeError("Cannot subscribe: WebSocket is not connected")

        channels = channels or [CHANNEL_ORDERBOOK_DELTA, CHANNEL_TICKER]
        invalid = set(channels) - ALL_CHANNELS
        if invalid:
            raise ValueError(f"Invalid channels: {invalid}. Must be one of {ALL_CHANNELS}")

        msg = {
            "id": self._next_msg_id(),
            "cmd": "subscribe",
            "params": {
                "channels": channels,
                "market_tickers": tickers,
            },
        }
        self._pending_acks[msg["id"]] = (set(channels), set(tickers))
        try:
            await self._send_control(msg)
        except (Exception, asyncio.CancelledError):
            self._pending_acks.pop(msg["id"], None)
            raise

        # Track state for reconnection
        self._sub_state.tickers.update(tickers)
        self._sub_state.channels.update(channels)
        for channel in channels:
            self._sub_state.by_channel.setdefault(channel, set()).update(tickers)

        self.logger.info(
            "Subscribed",
            ticker_count=len(tickers),
            channel_count=len(channels),
        )

    async def unsubscribe(self, tickers: List[str]) -> None:
        """
        Unsubscribe from all channels for the given tickers.

        Args:
            tickers: Tickers to unsubscribe from.
        """
        if not self.is_connected:
            self.logger.warning("Cannot unsubscribe: not connected")
            return

        # https://docs.kalshi.com/websockets/websocket-connection : unsubscribe
        # takes {"sids": [...]} and drops the whole subscription, so a sid that
        # also carries other tickers is trimmed with update_subscription /
        # delete_markets instead (the docs show that action; the sid form follows
        # the same schema).
        wanted = set(tickers)
        whole: List[int] = []
        partial: List[tuple] = []
        known: Set[str] = set()
        for sid, (_channel, subscribed) in self._sid_info.items():
            known |= subscribed
            hit = subscribed & wanted
            if hit and hit == subscribed:
                whole.append(sid)
            elif hit:
                partial.append((sid, sorted(hit)))

        if whole:
            await self._send_control({
                "id": self._next_msg_id(),
                "cmd": "unsubscribe",
                "params": {"sids": whole},
            })
        for sid, hit in partial:
            await self._send_control({
                "id": self._next_msg_id(),
                "cmd": "update_subscription",
                "params": {"sid": sid, "market_tickers": hit, "action": "delete_markets"},
            })

        unknown = sorted(wanted - known)
        if unknown:
            # No subscribed ack seen for these: keep the legacy message.
            self.logger.warning("Unsubscribe for tickers with unknown sid; sending legacy message", ticker_count=len(unknown))
            await self._send_control({
                "id": self._next_msg_id(),
                "cmd": "unsubscribe",
                "params": {
                    "channels": list(self._sub_state.channels),
                    "market_tickers": unknown,
                },
            })

        for sid in whole:
            self._forget_sid(sid)
        for sid, hit in partial:
            if sid in self._books:
                book = self._books[sid]
                book.remove(hit)
                if book.complete and not self._retiring(sid):
                    self._awaiting_snapshot.pop(sid, None)
            elif sid in self._sid_info:
                self._sid_info[sid][1].difference_update(hit)
        for command, (_, pending) in list(self._pending_acks.items()):
            pending.difference_update(tickers)
            if not pending:
                del self._pending_acks[command]
        self._sub_state.tickers.difference_update(tickers)
        for subscribed in self._sub_state.by_channel.values():
            subscribed.difference_update(tickers)

        self.logger.info("Unsubscribed", ticker_count=len(tickers))

    # ------------------------------------------------------------------
    # Callback registration (decorator-friendly)
    # ------------------------------------------------------------------

    def on_ticker(self, callback: MessageCallback) -> MessageCallback:
        """Register (or use as decorator) a callback for ticker channel messages."""
        self._callbacks[CHANNEL_TICKER].append(callback)
        return callback

    def on_orderbook(self, callback: MessageCallback) -> MessageCallback:
        """Register (or use as decorator) a callback for orderbook_delta channel messages."""
        self._callbacks[CHANNEL_ORDERBOOK_DELTA].append(callback)
        return callback

    def on_trade(self, callback: MessageCallback) -> MessageCallback:
        """Register (or use as decorator) a callback for trade channel messages."""
        self._callbacks[CHANNEL_TRADE].append(callback)
        return callback

    def on_fill(self, callback: MessageCallback) -> MessageCallback:
        """Register (or use as decorator) a callback for fill channel messages."""
        self._callbacks[CHANNEL_FILL].append(callback)
        return callback

    # ------------------------------------------------------------------
    # Sequence-gap detection
    # ------------------------------------------------------------------

    def book_in_sequence(self, ticker: str) -> bool:
        """Has this connection received a baseline with no known gap for the market?

        This does not check time, liquidity, price or whether a consumer processed
        its callbacks. Discard any cached book when the answer is False.
        """
        if not self.is_connected:
            return False
        return any(
            ticker in book.covered and not self._retiring(sid)
            for sid, book in self._books.items()
        )

    def _retiring(self, sid: int) -> bool:
        state = self._awaiting_snapshot.get(sid)
        return state is not None and state.unsubscribed_at is not None

    def _forget_sid(self, sid: int) -> None:
        self._sid_info.pop(sid, None)
        self._books.pop(sid, None)
        self._awaiting_snapshot.pop(sid, None)

    async def _invalidate_books(self) -> None:
        """An uninterpretable frame could contain an update for any active book."""
        for sid, book in list(self._books.items()):
            changed = bool(book.covered)
            book.covered.clear()
            await self._refresh(sid, restart=changed)

    async def _refresh(self, sid: int, *, restart: bool = False) -> None:
        book = self._books.get(sid)
        if book is None or self._retiring(sid):
            return
        if book.complete:
            self._awaiting_snapshot.pop(sid, None)
            return
        state = self._awaiting_snapshot.setdefault(sid, _GapState(since=_now()))
        if restart or not state.requested:
            state.requested = False
            await self._request_snapshot(sid)

    async def _accept_sequence(self, msg: Dict[str, Any], msg_type: str) -> bool:
        """One sequence per book subscription, one replacement per market."""
        if msg_type not in ("orderbook_delta", "orderbook_snapshot", "ok"):
            return True
        sid = msg.get("sid")
        if type(sid) is not int or sid < 1:
            if msg_type != "ok":
                await self._invalidate_books()
            return False

        if msg_type == "ok" and sid in self._sid_info and sid not in self._books:
            self._record_added(msg, sid)
            return False
        book = self._books.get(sid)
        if book is None or not self.is_connected:
            return False
        if sid in self._awaiting_snapshot:
            await self._check_snapshot_timeouts()
            if self._books.get(sid) is not book or self._retiring(sid):
                return False

        had_coverage = bool(book.covered)
        step = book.advance(msg.get("seq"))
        if step is Step.REPEATED:
            return False
        if step is Step.INVALID:
            await self._refresh(sid, restart=had_coverage)
            return False
        if step is Step.GAP:
            self.logger.warning("Order book sequence gap detected")

        if msg_type == "ok":
            self._record_added(msg, sid)
            accepted = False
        else:
            body = msg.get("msg")
            ticker = body.get("market_ticker") if isinstance(body, dict) else None
            if not isinstance(ticker, str) or not ticker or ticker.strip() != ticker:
                book.covered.clear()
                await self._refresh(sid, restart=had_coverage)
                return False
            accepted = book.accepts(ticker, snapshot=msg_type == "orderbook_snapshot")
            if not accepted and ticker in book.members and sid not in self._awaiting_snapshot:
                await self._refresh(sid)
                return False

        if step is Step.GAP or sid in self._awaiting_snapshot:
            await self._refresh(sid, restart=step is Step.GAP and had_coverage)
        return accepted

    async def _request_snapshot(self, sid: int) -> None:
        """Ask only for markets still waiting for a valid replacement."""
        book = self._books.get(sid)
        if book is None or book.complete:
            return
        try:
            await self._send_control({
                "id": self._next_msg_id(),
                "cmd": "update_subscription",
                "params": {
                    "sid": sid,
                    "action": "get_snapshot",
                    "market_tickers": sorted(book.members - book.covered),
                },
            })
            if sid in self._awaiting_snapshot:
                self._awaiting_snapshot[sid].requested = True
        except Exception:
            self.logger.warning("Snapshot request failed")

    async def _check_snapshot_timeouts(self) -> None:
        """
        Fallback for a snapshot that never comes (e.g. the get_snapshot payload
        is rejected): after ``_SNAPSHOT_TIMEOUT_S`` unsubscribe the sid, and once
        the 'unsubscribed' ack arrives (or the same timeout passes) subscribe its
        (channel, tickers) again. A new subscription gets a new sid and an
        initial snapshot (https://docs.kalshi.com/websockets/orderbook-updates:
        "unsubscribe, wait for unsubscribed, then subscribe again"). Once per gap.
        """
        now = _now()
        for sid, state in list(self._awaiting_snapshot.items()):
            if state.unsubscribed_at is None:
                if now - state.since < _SNAPSHOT_TIMEOUT_S:
                    continue
                self.logger.warning(
                    "No snapshot after sequence gap; unsubscribing to resubscribe",
                    sid=sid,
                    waited_s=round(now - state.since, 1),
                )
                try:
                    await self._send_control({
                        "id": self._next_msg_id(),
                        "cmd": "unsubscribe",
                        "params": {"sids": [sid]},
                    })
                    state.unsubscribed_at = now
                except Exception:
                    self.logger.warning("Fallback unsubscribe failed", sid=sid)
            elif now - state.unsubscribed_at >= _SNAPSHOT_TIMEOUT_S:
                self.logger.warning("No unsubscribed ack; resubscribing anyway", sid=sid)
                await self._resubscribe_sid(sid)

    async def _resubscribe_sid(self, sid: int) -> None:
        """Drop all state for ``sid`` and subscribe its (channel, tickers) afresh."""
        channel, tickers = self._sid_info.get(sid, (None, None))
        self._forget_sid(sid)
        if not tickers:
            return
        try:
            await self.subscribe(sorted(tickers), [channel])
        except Exception:
            self.logger.error("Resubscribe after sequence gap failed", sid=sid)

    def _record_subscribed(self, msg: Dict[str, Any]) -> None:
        """Map a 'subscribed' ack (msg.channel, msg.sid) to the tickers we asked for."""
        body = msg.get("msg")
        command = msg.get("id")
        if type(command) is not int:
            return
        pending = self._pending_acks.get(command)
        if not isinstance(body, dict) or pending is None:
            return
        channel, sid = body.get("channel"), body.get("sid")
        channels, tickers = pending
        if not isinstance(channel, str) or channel not in channels or type(sid) is not int or sid < 1:
            return
        if sid in self._sid_info and self._sid_info[sid][0] != channel:
            return
        channels.discard(channel)
        if not channels:
            del self._pending_acks[msg["id"]]
        self._sid_info.setdefault(sid, (channel, set()))[1].update(tickers)
        if channel == CHANNEL_ORDERBOOK_DELTA:
            self._books.setdefault(sid, BookSequence(self._sid_info[sid][1]))

    def _record_added(self, msg: Dict[str, Any], sid: int) -> None:
        """A repeated subscribe returns ok on the existing sid."""
        command = msg.get("id")
        if type(command) is not int or command not in self._pending_acks:
            return
        channels, requested = self._pending_acks[command]
        channel, tickers = self._sid_info[sid]
        body = msg.get("msg")
        names = body.get("market_tickers") if isinstance(body, dict) else None
        if (
            channel not in channels
            or not isinstance(names, list)
            or not all(isinstance(name, str) for name in names)
            or not requested.issubset(names)
        ):
            return
        tickers.update(requested)
        channels.discard(channel)
        if not channels:
            del self._pending_acks[command]

    async def _on_unsubscribed(self, msg: Dict[str, Any]) -> None:
        sid = msg.get("sid")
        if type(sid) is not int or sid < 1:
            return
        state = self._awaiting_snapshot.get(sid)
        if state is not None and state.unsubscribed_at is not None:
            await self._resubscribe_sid(sid)
        else:
            self._forget_sid(sid)

    # ------------------------------------------------------------------
    # Message dispatch
    # ------------------------------------------------------------------

    async def _dispatch(self, raw: str) -> None:
        """Parse an incoming JSON message and fan out to callbacks + EventBus."""
        try:
            msg = exchange_object(raw)
        except (ValueError, RecursionError, TypeError):
            self.logger.warning("Dropping invalid WebSocket frame")
            await self._invalidate_books()
            return

        msg_type = msg.get("type")
        if not isinstance(msg_type, str):
            await self._invalidate_books()
            return

        # Map Kalshi message types to our internal channel keys and EventBus event types
        channel_map: Dict[str, str] = {
            "ticker": CHANNEL_TICKER,
            "orderbook_delta": CHANNEL_ORDERBOOK_DELTA,
            "orderbook_snapshot": CHANNEL_ORDERBOOK_DELTA,
            "trade": CHANNEL_TRADE,
            "fill": CHANNEL_FILL,
        }

        event_bus_map: Dict[str, str] = {
            "ticker": EVENT_PRICE_UPDATE,
            "orderbook_delta": EVENT_ORDERBOOK_UPDATE,
            "orderbook_snapshot": EVENT_ORDERBOOK_UPDATE,
            "trade": EVENT_TRADE_EXECUTED,
            "fill": EVENT_FILL_RECEIVED,
        }

        if msg_type == "ok":
            await self._accept_sequence(msg, msg_type)
            return
        if msg_type == "subscribed":
            self._record_subscribed(msg)
            return
        if msg_type == "unsubscribed":
            await self._on_unsubscribed(msg)
            return

        channel = channel_map.get(msg_type)
        if channel is None:
            # Subscription confirmations, errors, etc. -- log and skip
            self.logger.debug("Unhandled message type")
            return

        if not await self._accept_sequence(msg, msg_type):
            return

        # Fan out to registered per-channel callbacks
        for cb in self._callbacks.get(channel, []):
            try:
                await cb(msg)
            except Exception:
                self.logger.error(
                    "User callback error",
                    channel=channel,
                )

        # Publish to global EventBus
        if self.publish_to_event_bus:
            event_type = event_bus_map.get(msg_type)
            if event_type:
                try:
                    bus = EventBus.get_instance()
                    await bus.publish(event_type, msg)
                except Exception:
                    self.logger.warning(
                        "EventBus publish error",
                        event_type=event_type,
                    )

    # ------------------------------------------------------------------
    # Main event loop
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """
        Main event loop: read messages and dispatch.

        Blocks until :meth:`close` is called. Automatically reconnects on
        unexpected disconnections.
        """
        if not self.is_connected:
            raise RuntimeError("Must call connect() before run()")

        if self._reader_active:
            raise RuntimeError("WebSocket reader is already running")
        self._reader_active = True
        self._should_run = True
        self.logger.info("WebSocket event loop started")

        # Start the keepalive ping task
        ping_task = asyncio.create_task(self._keepalive_loop())

        try:
            while self._should_run:
                try:
                    await self._check_snapshot_timeouts()
                    # poll fast while a stale book is waiting on its snapshot
                    wait = _SNAPSHOT_TIMEOUT_S if self._awaiting_snapshot else _RECV_TIMEOUT_S
                    raw = await asyncio.wait_for(self._ws.recv(), timeout=wait)
                    if self._should_run:
                        await self._dispatch(raw)
                except asyncio.TimeoutError:
                    # No message received within 30s -- normal, the ping keeps
                    # the connection alive.
                    continue
                except websockets.exceptions.ConnectionClosed as exc:
                    if not self._should_run:
                        break
                    self.logger.warning(
                        "WebSocket connection closed unexpectedly",
                        code=exc.code,
                    )
                    self._state = ConnectionState.DISCONNECTED
                    await self._reconnect()
                except Exception:
                    if not self._should_run:
                        break
                    self.logger.error(
                        "Unexpected error in event loop",
                    )
                    self._state = ConnectionState.DISCONNECTED
                    await self._reconnect()
        finally:
            ping_task.cancel()
            try:
                if self._should_run:
                    await self.close()
            finally:
                self._reader_active = False
                await asyncio.gather(ping_task, return_exceptions=True)
                self.logger.info("WebSocket event loop stopped")

    async def _keepalive_loop(self) -> None:
        """Send periodic WebSocket pings to keep the connection alive."""
        while self._should_run:
            try:
                await asyncio.sleep(_PING_INTERVAL_S)
                if self._ws and self.is_connected:
                    await self._ws.ping()
                    self.logger.debug("Keepalive ping sent")
            except asyncio.CancelledError:
                break
            except Exception:
                self.logger.warning("Keepalive ping failed")

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Gracefully shut down the WebSocket connection."""
        self.logger.info("Closing WebSocket connection")
        if self._state is ConnectionState.CLOSING:
            return
        self._generation += 1
        self._should_run = False
        self._state = ConnectionState.CLOSING
        self._sub_state = _SubscriptionState()
        try:
            await self._release_transport()
        finally:
            self._state = ConnectionState.DISCONNECTED
        self.logger.info("WebSocket connection closed")

    # ------------------------------------------------------------------
    # Async context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "KalshiWebSocket":
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.close()
