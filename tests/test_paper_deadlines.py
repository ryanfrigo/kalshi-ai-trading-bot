"""No exchange, provider, sleeps or wall-clock changes. One fictional signal."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.paper import runner, tracker
from kalshi_toolbox.paper.signals import ScanError
from kalshi_toolbox.utils import market_quote
from tests.test_paper_public import example

KEY = "DEMO-ABC"


@pytest.fixture
def scan(tmp_path, monkeypatch):
    monkeypatch.setattr(tracker, "DB_PATH", str(tmp_path / "paper.db"))
    client = AsyncMock()
    row = example()
    client.get_market.return_value = {"market": row}
    clock = SimpleNamespace(value=1000.0)
    clock.monotonic = lambda: clock.value
    monkeypatch.setattr(market_quote, "time", clock)
    monkeypatch.setattr(runner, "time", clock, raising=False)
    monkeypatch.setattr(runner, "PublicMarkets", lambda: client)
    monkeypatch.setattr(runner, "read_decision", lambda path, ticker: object())
    draft = SimpleNamespace(side="YES", entry_price=0.59, confidence=0.76, rationale="fictional")
    monkeypatch.setattr(runner, "analyze", AsyncMock(return_value=draft))
    return client, row, clock


async def run():
    return await runner.scan_and_log(KEY, decision="test.json")


@pytest.mark.parametrize("delay", [-1, 60.001, 90])
@pytest.mark.parametrize("stage", ["request", "close", "writer", "insert"])
async def test_guard_covers_the_last_observation_through_the_locked_insert(
    scan, monkeypatch, stage, delay
):
    client, row, clock = scan

    def drift():
        clock.value = 1000 + delay

    async def market(_):
        if stage == "request" and client.get_market.await_count == 2:
            drift()
        return {"market": row}

    async def close():
        if stage == "close":
            drift()

    connect = tracker.get_connection

    def connection():
        conn = connect()

        def before(sql):
            if client.get_market.await_count < 2:
                return
            if (
                stage == "writer"
                and sql.startswith("BEGIN")
                or stage == "insert"
                and "INSERT INTO signals" in sql
            ):
                drift()

        conn.set_trace_callback(before)
        return conn

    monkeypatch.setattr(tracker, "get_connection", connection)
    client.get_market.side_effect = market
    client.close.side_effect = close
    with pytest.raises(ScanError):
        await run()
    assert clock.value == 1000 + delay
    assert not tracker.get_all_signals()
    client.close.assert_awaited_once()


@pytest.mark.parametrize("field", ["close_time", "latest_expiration_time", "quote_time"])
async def test_quote_at_or_past_a_wall_clock_boundary_cannot_be_saved(scan, monkeypatch, field):
    client, row, _ = scan
    origin = datetime.now(timezone.utc)
    row[field] = (origin + timedelta(seconds=-59 if field == "quote_time" else 2)).isoformat()

    class MarketClock(datetime):
        elapsed = 0

        @classmethod
        def now(cls, tz=None):
            return origin + timedelta(seconds=cls.elapsed)

    monkeypatch.setattr(market_quote, "datetime", MarketClock)

    async def shift():
        MarketClock.elapsed = 2

    client.close.side_effect = shift
    with pytest.raises(ScanError):
        await run()
    assert not tracker.get_all_signals()


@pytest.mark.parametrize("replace", [False, True])
async def test_never_send_a_scan_to_a_replaced_or_switched_ledger(scan, monkeypatch, replace):
    client, _, _ = scan
    original = Path(tracker.DB_PATH)
    other = original.with_name("other.db")

    async def switch():
        if replace:
            original.rename(other)
            from shutil import copyfile

            copyfile(other, original)
        else:
            monkeypatch.setattr(tracker, "DB_PATH", str(other))

    client.close.side_effect = switch
    with pytest.raises(ScanError):
        await run()
    if not replace:
        assert not other.exists()
        monkeypatch.setattr(tracker, "DB_PATH", str(original))
    assert not tracker.get_all_signals()


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize(
    "contradiction", [{"error": "bad"}, {"ticker": "OTHER"}, {"success": False}]
)
async def test_the_envelope_is_part_of_the_scan_evidence(scan, first, contradiction):
    client, row, _ = scan
    bad = dict(market=row, **contradiction)
    good = {"market": row}
    client.get_market.side_effect = [bad, good] if first else [good, bad]
    with pytest.raises(ScanError):
        await run()
    if first:
        runner.analyze.assert_not_awaited()
    assert not tracker.get_all_signals()


async def test_a_fresh_confirmation_starts_a_new_observation_and_unrelated_writes_survive(scan):
    client, _, clock = scan

    async def unrelated(*args, **kwargs):
        clock.value += 90
        tracker.log_signal("ANOTHER", "Another signal", "NO", 0.44, 0.7, "note")
        return runner.analyze.return_value

    runner.analyze.side_effect = unrelated

    async def close():
        clock.value += 5

    client.close.side_effect = close
    assert await run() == 1
    assert sorted(row["market_id"] for row in tracker.get_all_signals()) == ["ANOTHER", KEY]


@pytest.mark.parametrize("cache", ["server", "age", "both", "wall_rewind"])
@pytest.mark.parametrize("delay", [0.5, 1.001])
async def test_a_cache_clock_is_not_reset_when_the_confirmation_arrives(
    scan, monkeypatch, cache, delay
):
    from email.utils import format_datetime
    import httpx
    from kalshi_toolbox.paper import public

    _, row, clock = scan
    now = datetime.now(timezone.utc).replace(microsecond=0)
    clock.time = lambda: now.timestamp() + (clock.value - 1000) * (
        -1 if cache == "wall_rewind" else 1
    )
    monkeypatch.setattr(public, "time", clock)
    stamp = now - timedelta(seconds=0 if cache == "age" else 59)
    headers = {
        "Date": format_datetime(stamp, usegmt=True),
        "Age": "0" if cache in ("server", "wall_rewind") else "59",
    }

    def serve(_):
        return httpx.Response(200, json={"market": row}, headers=headers)

    class Client(public.PublicMarkets):
        async def close(self):
            await super().close()
            clock.value += delay

    client = Client(transport=httpx.MockTransport(serve))
    monkeypatch.setattr(runner, "PublicMarkets", lambda: client)
    if delay < 1:
        assert await run() == 1
    else:
        with pytest.raises(ScanError):
            await run()
        assert not tracker.get_all_signals()


def test_an_expired_scan_waiting_for_a_real_writer_never_leaves_a_row(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    from threading import Event

    monkeypatch.setattr(tracker, "DB_PATH", str(tmp_path / "write.db"))
    connect = tracker.get_connection
    waiting, expired = Event(), Event()

    def contended():
        conn = connect()
        conn.set_trace_callback(lambda sql: waiting.set() if sql == "BEGIN IMMEDIATE" else None)
        return conn

    with closing(connect()) as holder, ThreadPoolExecutor(max_workers=1) as pool:
        holder.execute("BEGIN IMMEDIATE")
        monkeypatch.setattr(tracker, "get_connection", contended)
        writer = pool.submit(
            tracker.log_signal,
            KEY,
            "Blocked",
            "NO",
            0.44,
            0.63,
            "fixture",
            current=lambda: not expired.is_set(),
            once_per_market=True,
        )
        try:
            assert waiting.wait(timeout=4)
            assert not writer.done()
            expired.set()
        finally:
            holder.rollback()
        with pytest.raises(ValueError, match="no longer current"):
            writer.result(timeout=5)
    assert not tracker.get_pending_signals()


@pytest.mark.parametrize("delay", [60.001, -0.1])
async def test_dont_analyze_the_first_response_if_delivery_exceeded_the_window(scan, delay):
    client, row, clock = scan

    async def slow(_):
        clock.value += delay
        return {"market": row}

    client.get_market.side_effect = slow
    with pytest.raises(ScanError):
        await run()
    runner.analyze.assert_not_awaited()
    assert not tracker.get_pending_signals()


async def test_first_read_cannot_switch_the_ledger_before_analysis(scan, monkeypatch, tmp_path):
    client, row, _ = scan
    other = tmp_path / "other.db"

    async def switch(_):
        monkeypatch.setattr(tracker, "DB_PATH", str(other))
        return {"market": row}

    client.get_market.side_effect = switch
    with pytest.raises(ScanError):
        await run()
    runner.analyze.assert_not_awaited()
    assert not other.exists()
