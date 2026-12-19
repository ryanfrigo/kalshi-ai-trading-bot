"""A gap affects the subscription. Only a replacement for a particular market restores it."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from kalshi_toolbox.clients import kalshi_ws as api

BOOK = api.CHANNEL_ORDERBOOK_DELTA


def frame(ticker, seq, *, snapshot=False, sid=7, **changes):
    msg = {"market_ticker": ticker}
    if snapshot:
        msg.update(yes_dollars_fp=[["0.3900", "3.00"]], no_dollars_fp=[])
    else:
        msg.update(price_dollars="0.3900", side="yes", delta_fp="1.00")
    return json.dumps(
        {
            "type": "orderbook_snapshot" if snapshot else "orderbook_delta",
            "seq": seq,
            "sid": sid,
            "msg": msg,
            **changes,
        }
    )


def reply(command, *, sid=7, channel=BOOK):
    return json.dumps(
        {"id": command["id"], "type": "subscribed", "msg": {"channel": channel, "sid": sid}}
    )


def ok(command, seq, tickers, sid=7):
    return json.dumps(
        {
            "id": command["id"],
            "type": "ok",
            "seq": seq,
            "sid": sid,
            "msg": {"market_tickers": tickers},
        }
    )


@pytest.fixture
async def feed(monkeypatch):
    monkeypatch.setattr(api.KalshiWebSocket, "_load_private_key", lambda _: None)
    monkeypatch.setattr(api.KalshiWebSocket, "logger", Mock())
    ws = api.KalshiWebSocket(api_key="fictional", publish_to_event_bus=False)
    ws._state = api.ConnectionState.CONNECTED
    ws._ws = AsyncMock()
    received = []
    sent = []
    ws._ws.send.side_effect = lambda raw: sent.append(json.loads(raw))

    async def capture(msg):
        received.append((msg["msg"]["market_ticker"], msg["seq"]))

    ws.on_orderbook(capture)
    await ws.subscribe(["B", "A"], [BOOK])
    await ws._dispatch(reply(sent[-1]))
    return SimpleNamespace(ws=ws, send=ws._dispatch, got=received, sent=sent)


async def gap(f):
    await f.send(frame("A", 1, snapshot=True))
    await f.send(frame("B", 2, snapshot=True))
    await f.send(frame("A", 5))


async def test_gap_needs_replacements_for_both_markets(feed):
    f = feed
    await gap(f)
    await f.send(frame("A", 6, snapshot=True))
    await f.send(frame("B", 7))
    await f.send(frame("A", 8))
    assert f.got == [("A", 1), ("B", 2), ("A", 6), ("A", 8)]
    assert f.sent[-1]["params"] == {
        "sid": 7,
        "action": "get_snapshot",
        "market_tickers": ["A", "B"],
    }
    assert f.ws.book_in_sequence("A") and not f.ws.book_in_sequence("B")
    await f.send(frame("B", 9, snapshot=True))
    await f.send(frame("B", 10))
    assert f.got[-2:] == [("B", 9), ("B", 10)]
    assert f.ws.book_in_sequence("B") and not f.ws._awaiting_snapshot


async def test_a_late_snapshot_cannot_rewind_or_unlock_a_book(feed):
    f = feed
    await gap(f)
    await f.send(frame("A", 2, snapshot=True))
    await f.send(frame("B", 5, snapshot=True))
    await f.send(frame("A", 6))
    assert f.got == [("A", 1), ("B", 2)]
    assert len(f.sent) == 2


async def test_second_gap_invalidates_the_partially_recovered_book(feed):
    f = feed
    await gap(f)
    await f.send(frame("A", 6, snapshot=True))
    await f.send(frame("B", 9))
    await f.send(frame("A", 10))
    await f.send(frame("B", 11, snapshot=True))
    await f.send(frame("A", 12))
    assert f.got == [("A", 1), ("B", 2), ("A", 6), ("B", 11)]
    assert len(f.sent) == 3 and not f.ws.book_in_sequence("A")


async def test_unsubscribing_a_stale_peer_finishes_recovery_and_rejects_late_frames(feed):
    f = feed
    await gap(f)
    await f.send(frame("B", 6, snapshot=True))
    await f.ws.unsubscribe(["A"])
    await f.send(ok(f.sent[-1], 7, ["B"]))
    await f.send(frame("B", 8))
    await f.send(frame("A", 9, snapshot=True))
    assert f.got[-1] == ("B", 8) and not f.ws._awaiting_snapshot
    await f.ws.unsubscribe(["B"])
    await f.send(frame("B", 10, snapshot=True))
    assert f.got[-1] == ("B", 8) and not f.ws.book_in_sequence("B")


async def test_ack_on_existing_channel_tracks_new_ticker_and_consumes_sequence(feed):
    f = feed
    await f.send(frame("A", 1, snapshot=True))
    await f.send(frame("B", 2, snapshot=True))
    await f.ws.subscribe(["C"], [BOOK])
    await f.send(ok(f.sent[-1], 3, ["A", "B", "C"]))
    await f.send(frame("A", 4))
    await f.send(frame("C", 5, snapshot=True))
    await f.send(frame("B", 6))
    assert f.got[-3:] == [("A", 4), ("C", 5), ("B", 6)]
    assert not f.ws._pending_acks and f.ws._sid_info[7] == (BOOK, {"A", "B", "C"})
    await f.send(frame("C", 9))
    assert f.sent[-1]["params"]["market_tickers"] == ["A", "B", "C"]


async def test_unrequested_or_never_snapshotted_market_cannot_deliver_a_delta(feed):
    f = feed
    await f.send(frame("A", 1))
    await f.send(frame("Z", 2, snapshot=True))
    await f.send(frame("B", 3))
    await f.send(frame("A", 4, snapshot=True, sid=11))
    assert not f.got
    assert len(f.sent) == 2


@pytest.mark.parametrize("bad", [None, 0, -1, True, 1.5, "7", [], {}])
async def test_invalid_or_unacknowledged_subscription_and_sequence_never_fill_a_gap(feed, bad):
    f = feed
    await gap(f)
    await f.send(frame("A", 6, snapshot=True, sid=bad))
    await f.send(frame("B", bad, snapshot=True))
    await f.send(frame("A", 7))
    assert f.got == [("A", 1), ("B", 2)]


@pytest.mark.parametrize("member", ["", " A", "Z", None, [], {}])
async def test_wrong_or_missing_identity_cannot_act_as_a_snapshot(feed, member):
    f = feed
    await gap(f)
    await f.send(frame(member, 6, snapshot=True))
    await f.send(frame("B", 7))
    assert f.got == [("A", 1), ("B", 2)]


async def test_feed_disconnect_and_retired_sid_clear_readiness(feed):
    f = feed
    await f.send(frame("A", 1, snapshot=True))
    assert f.ws.book_in_sequence("A")
    await f.send(json.dumps({"type": "unsubscribed", "sid": 7, "seq": 2}))
    assert not f.ws.book_in_sequence("A")
    await f.send(frame("A", 3, snapshot=True))
    assert f.got == [("A", 1)]
    await f.ws.subscribe(["A"], [BOOK])
    await f.send(reply(f.sent[-1], sid=8))
    await f.send(frame("A", 1, sid=8, snapshot=True))
    assert f.ws.book_in_sequence("A")
    await f.ws.close()
    assert not f.ws.book_in_sequence("A")


async def test_detect_snapshot_for_only_one_market_then_resubscribe_after_timeout(
    feed, monkeypatch
):
    f = feed
    now = [123.0]
    monkeypatch.setattr(api, "_now", lambda: now[0])
    await gap(f)
    await f.send(frame("A", 6, snapshot=True))
    now[0] += 6
    await f.ws._check_snapshot_timeouts()
    assert f.sent[-1]["cmd"] == "unsubscribe"
    assert not f.ws.book_in_sequence("A")
    await f.send(frame("B", 7, snapshot=True))
    await f.send(json.dumps({"type": "unsubscribed", "sid": 7, "seq": 8}))
    assert f.sent[-1]["params"]["market_tickers"] == ["A", "B"]
    await f.send(frame("B", 9, snapshot=True))
    assert f.got[-1] == ("A", 6)


async def test_non_book_messages_never_repair_or_advance_orderbook_sequence(feed):
    f = feed
    await f.send(frame("A", 1, snapshot=True))
    await f.send(json.dumps({"type": "ticker", "sid": 7, "seq": 3}))
    await f.send(frame("A", 2))
    assert f.got[-1] == ("A", 2)
    assert len(f.sent) == 1


async def test_malformed_json_poisons_every_active_book_until_replaced(feed):
    f = feed
    await f.send(frame("A", 1, snapshot=True))
    await f.send(frame("B", 2, snapshot=True))
    await f.send('{"type":"orderbook_delta","sid":7,"seq":3,"seq":4}')
    assert not any(f.ws.book_in_sequence(t) for t in ("A", "B"))
    await f.send(frame("B", 4, snapshot=True))
    await f.send(frame("A", 5))
    assert f.got == [("A", 1), ("B", 2), ("B", 4)]


async def test_sequenced_control_ack_cannot_hide_a_gap(feed):
    f = feed
    await f.send(frame("A", 1, snapshot=True))
    await f.send(frame("B", 2, snapshot=True))
    await f.ws.subscribe(["C"], [BOOK])
    await f.send(ok(f.sent[-1], 4, ["A", "B", "C"]))
    assert f.sent[-1]["params"]["market_tickers"] == ["A", "B", "C"]
    await f.send(frame("A", 5))
    assert f.got == [("A", 1), ("B", 2)]


async def test_stale_and_foreign_add_ack_cannot_supply_members(feed):
    f = feed
    await f.send(frame("A", 1, snapshot=True))
    await f.ws.subscribe(["C"], [BOOK])
    command = f.sent[-1]
    await f.send(ok(command, 1, ["A", "B", "C"]))
    await f.send(ok(command, 2, ["A", "B", "Z"]))
    await f.send(ok({"id": True}, 3, ["A", "B", "C"]))
    await f.send(frame("C", 4, snapshot=True))
    assert f.got == [("A", 1)]
    await f.send(ok(command, 5, ["A", "B", "C"]))
    await f.send(frame("C", 6, snapshot=True))
    assert f.got[-1] == ("C", 6)


async def test_consecutive_replays_against_a_market_by_market_oracle(feed, monkeypatch):
    """Mix 1,500 deliveries. Count a book only since its last uninterrupted baseline."""
    from random import Random

    rng = Random(2719)
    monkeypatch.setattr(api, "_now", lambda: 100.0)
    last = 0
    baseline = {}
    for _ in range(1500):
        ticker = rng.choice(("A", "B"))
        seq = max(1, last + rng.choice((-2, 0, 1, 1, 1, 1, 1, 2, 3)))
        snapshot = rng.random() < 0.29
        before = len(feed.got)
        expected = []
        if seq > last:
            if seq != last + 1:
                baseline.clear()
            if snapshot:
                baseline[ticker] = seq
            if ticker in baseline:
                expected = [(ticker, seq)]
            last = seq
        await feed.send(frame(ticker, seq, snapshot=snapshot))
        assert feed.got[before:] == expected
        assert {name for name in ("A", "B") if feed.ws.book_in_sequence(name)} == baseline.keys()
