"""Local fakes only. An uncertain submission must survive a new Python process."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.clients.kalshi_client import (
    KalshiAPIError,
    KalshiOrderBlocked,
    KalshiOrderOutcomeUnknown,
)
from kalshi_toolbox.utils import daily_receipts
from kalshi_toolbox.utils.daily_receipts import DailyReceipts
from kalshi_toolbox.utils.records import RecordError, read_records
from tests.test_compounder_live_path import FakeClient, _compounder, _opp


@pytest.fixture
def log(tmp_path, monkeypatch):
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path / "private"))
    monkeypatch.setattr("kalshi_toolbox.strategies.safe_compounder.asyncio.sleep", AsyncMock())
    return DailyReceipts().path


async def run(client, *, dry=False):
    return await _compounder(client, dry_run=dry)._place_resting_orders(
        [_opp("FIRST"), _opp("NEXT")], portfolio=10_000, cash=10_000
    )


async def assert_blocked_after_restart(log, monkeypatch, tmp_path):
    before = log.read_bytes()
    # Change working directory and use a fresh client which sees no activity.
    monkeypatch.chdir(tmp_path)
    client = FakeClient()
    result = await run(client)
    assert result["errors"] == 1 and result["placed"] == 0
    assert client.placed == []
    assert log.read_bytes() == before


@pytest.mark.parametrize(
    "reply",
    [
        TimeoutError("sensitive"),
        RuntimeError("503"),
        KalshiAPIError("RISK_HALT: text alone is insufficient"),
        KalshiAPIError("timeout", status_code=408),
        KalshiAPIError("conflict", status_code=409),
        KalshiOrderOutcomeUnknown("sensitive", status_code=400),
        {},
        {"order_id": "id"},
        {"order_id": "id", "ticker": "WRONG", "fill_count": "0"},
        {"order_id": "id", "client_order_id": "WRONG", "fill_count": "0"},
        {"order_id": "id", "fill_count": "-1.00"},
        {"order_id": "id", "fill_count": "1.005"},
        {"order_id": "id", "fill_count": "9", "remaining_count": "4"},
        {"order_id": "id", "fill_count": "0", "status": "failed"},
    ],
)
async def test_uncertain_request_survives_restart(
    reply, log, monkeypatch, tmp_path, caplog, capsys
):
    client = FakeClient()

    async def interrupted(**kw):
        client.placed.append(kw)
        if isinstance(reply, Exception):
            raise reply
        return reply

    client.place_order = interrupted
    result = await run(client)
    assert result["errors"] == 1 and result["placed"] == 0
    (sent,) = client.placed
    (row,) = read_records(log)
    assert row["state"] == "intent"
    assert row["client_order_id"] == sent["client_order_id"]
    assert row["count"] == sent["count"] and row["no_limit_cents"] == sent["no_price"]
    assert "sensitive" not in caplog.text + capsys.readouterr().out + log.read_text()
    await assert_blocked_after_restart(log, monkeypatch, tmp_path)


async def test_cancellation_during_transport_cannot_erase_the_synchronous_intent(
    log, tmp_path, monkeypatch
):
    client = FakeClient()
    seen = []

    async def transport(**kw):
        seen.append(read_records(log)[0]["client_order_id"] == kw["client_order_id"])
        raise asyncio.CancelledError()

    client.place_order = transport
    with pytest.raises(asyncio.CancelledError):
        await run(client)
    assert seen == [True]
    await assert_blocked_after_restart(log, monkeypatch, tmp_path)


async def test_acknowledgement_write_failure_stops_and_preserves_the_intent(
    log, monkeypatch, tmp_path
):
    append = daily_receipts.append_locked

    def flaky(path, rows):
        if rows[0]["state"] == "acknowledged":
            raise OSError("full")
        append(path, rows)

    monkeypatch.setattr(daily_receipts, "append_locked", flaky)
    client = FakeClient()
    result = await run(client)
    assert result["placed"] == result["errors"] == len(client.placed) == 1
    await assert_blocked_after_restart(log, monkeypatch, tmp_path)


async def test_intent_write_failure_prevents_any_submission(log, monkeypatch):
    def full(*_):
        raise OSError("full")

    monkeypatch.setattr(daily_receipts, "append_locked", full)
    client = FakeClient()
    assert (await run(client))["errors"] == 1
    assert not client.placed


async def test_dry_run_does_not_even_create_a_lock(log):
    assert (await run(FakeClient(), dry=True))["placed"] == 2
    assert not log.parent.exists()


async def test_definitive_veto_and_fractional_acceptance_are_separate(log):
    client = FakeClient()
    client.place_order = AsyncMock(
        side_effect=[
            KalshiOrderBlocked("reason"),
            {"order_id": "exchange", "fill_count": "0.35", "remaining_count": "10.65"},
        ]
    )
    stats = await run(client)
    assert stats["errors"] == 1 and stats["filled"] == 0.35 and stats["placed"] == 1
    rows = read_records(log)
    assert [r["state"] for r in rows] == ["intent", "rejected", "intent", "acknowledged"]
    assert rows[-1]["fill_count"] == "0.35"
    assert DailyReceipts().pending is None
    if os.name == "posix":
        assert log.stat().st_mode & 0o077 == 0


def test_only_one_plan_can_begin_from_the_same_snapshot(log):
    barrier = Barrier(2)

    def compete(number):
        ledger = DailyReceipts()
        barrier.wait(timeout=5)
        try:
            ledger.begin(str(number), "FIRST", 1, 80)
        except RecordError:
            return False
        return True

    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(compete, [1, 2])) == 1
    assert len(read_records(log)) == 1


async def test_even_a_finished_intervening_order_invalidates_an_older_plan(log):
    client = FakeClient()

    async def during_read(**kwargs):
        other = DailyReceipts()
        other.begin("other", "FIRST", 1, 80)
        other.acknowledge("other", "confirmed", "0.00")
        return {"cursor": "", "orders": []}

    client.get_orders = during_read
    assert (await run(client))["errors"] == 1
    assert not client.placed and len(read_records(log)) == 2


@pytest.mark.parametrize("damage", ["", " ", "{", "{}", '{"state":"rejected"}'])
async def test_invalid_log_is_preserved(log, damage):
    log.parent.mkdir()
    log.write_text(damage)
    client = FakeClient()
    assert (await run(client))["errors"] == 1
    assert not client.placed and log.read_text() == damage


async def test_duplicate_exchange_order_id_needs_review(log):
    client = FakeClient()
    client.place_order = AsyncMock(return_value={"order_id": "same", "fill_count": "0.00"})
    assert (await run(client))["errors"] == 1
    with pytest.raises(RecordError):
        DailyReceipts()
