"""Failure injection around a guarded order. Every exchange call is in memory."""

import asyncio
import os
from pathlib import Path
import subprocess
import sys

import httpx
import pytest

from kalshi_toolbox import mcp_server as server
from kalshi_toolbox.agent import journal, journal_store
from kalshi_toolbox.agent.learnings import reconcile_outcomes
from kalshi_toolbox.agent.pending import resolve_pending
from kalshi_toolbox.clients.kalshi_client import KalshiAPIError
from tests import test_mcp_mutating as exchange
from tests.test_pending_resolver import FakeClient


ex = exchange.ex
path = Path(journal.DEFAULT_JOURNAL_PATH)


async def send(ex, action="buy"):
    if action == "sell":
        ex.positions["T-A"] = "3.00"
        return await server.close("T-A", count=2, price=0.49, confirm=True)
    return await server.trade("T-A", "yes", count=2, price=0.49, confirm=True)


@pytest.mark.parametrize("action", ["buy", "sell"])
async def test_cancellation_leaves_searchable_intent_and_holds_the_next_request(ex, monkeypatch, action):
    real = ex.handle

    def stop(request):
        reply = real(request)
        if request.method == "POST":
            raise asyncio.CancelledError
        return reply

    monkeypatch.setattr(ex, "handle", stop)
    with pytest.raises(asyncio.CancelledError):
        await send(ex, action)
    assert len(ex.posts) == 1
    pending, = journal.load_journal()
    assert journal.is_pending(pending)
    assert pending["order_outcome"] == "outcome_unknown"
    assert pending["client_order_id"] == ex.posts[0]["client_order_id"]
    assert pending["count"] == 2 and pending["ticker"] == "T-A"
    assert pending["limit_price"] == 0.49 and pending["action"] == action
    assert pending["order_type"] == "limit"
    assert pending["side"] == "yes" and pending["order_id"] is None
    raw = path.read_bytes()
    monkeypatch.setattr(ex, "handle", real)
    # A fresh process may see neither a position nor an order right away.
    ex.resting.clear()
    ex.positions.clear()
    ex.markets["T-B"] = dict(ex.markets["T-A"])
    again = await server.trade("T-B", "yes", 1, confirm=True)
    assert not again["ok"] and again["reason"] == "pending_order"
    assert len(ex.posts) == 1 and path.read_bytes() == raw


async def test_request_is_saved_and_fsynced_before_dispatch(ex, monkeypatch):
    events = []
    real = ex.handle
    sync = os.fsync

    def synced(fd):
        sync(fd)
        stat = os.fstat(fd)
        events.append(("sync", stat.st_ino))

    def observe(request):
        if request.method == "POST":
            events.append(("send", path.stat().st_ino if path.exists() else None))
            events.append(("dir", path.parent.stat().st_ino))
            events.append(("before", journal.load_journal()))
        return real(request)

    monkeypatch.setattr(os, "fsync", synced)
    monkeypatch.setattr(ex, "handle", observe)
    out = await send(ex)
    assert out["ok"] and out["order_state"] == "resting"
    send_index = next(i for i, (op, _) in enumerate(events) if op == "send")
    assert ("sync", events[send_index][1]) in events[:send_index]
    if os.name == "posix":
        assert ("sync", events[send_index + 1][1]) in events[:send_index]
        assert path.stat().st_mode & 0o777 == 0o600
    before, = events[send_index + 2][1]
    after, = journal.load_journal()
    assert before["client_order_id"] == after["client_order_id"] == out["client_order_id"]
    assert before["order_outcome"] == "outcome_unknown"
    assert after["order_outcome"] == "resting"
    ex.resting.clear()
    assert (await send(ex))["reason"] == "pending_order"
    assert len(ex.posts) == 1


@pytest.mark.parametrize("action", ["buy", "sell"])
async def test_unsafe_storage_prevents_dispatch(ex, monkeypatch, caplog, action):
    def broken(*args, **kwargs):
        raise OSError("sensitive-runtime-path")

    monkeypatch.setattr(journal_store, "reserve_order", broken)
    result = await send(ex, action)
    assert not result["ok"] and result["reason"] == "journal_failure"
    assert result["order_state"] == "not_sent" and not result["journaled"]
    assert "sensitive-runtime-path" not in str(result) + caplog.text
    assert not ex.posts and not path.exists()


@pytest.mark.parametrize("data", [b'{"truncated":', b'null\n', b'[]\n', b'{"a":1,"a":2}\n',
                                   b'{"a":NaN}\n', b'{"a":1e400}\n', b'\xff'])
async def test_damaged_journal_cannot_be_replaced_or_extended_by_order(ex, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    out = await send(ex)
    assert not out["ok"] and not ex.posts and path.read_bytes() == data


@pytest.mark.parametrize("target", ["file", "lock", "hardlink"])
async def test_no_link_following_for_reservations(ex, tmp_path, target):
    original = tmp_path / "other.jsonl"
    original.write_bytes(b'{}\n')
    path.parent.mkdir(parents=True, exist_ok=True)
    if target == "hardlink":
        os.link(original, path)
    else:
        link = path if target == "file" else Path(str(path) + ".lock")
        link.symlink_to(original)
    result = await send(ex)
    assert not result["ok"] and result["order_state"] == "not_sent"
    assert not ex.posts and original.read_bytes() == b'{}\n'


async def test_concurrent_journal_change_invalidates_preflight(ex, monkeypatch):
    real = ex.handle

    def competing_read(request):
        if request.url.path.endswith("/markets/T-A"):
            journal.append_decision({"ticker": "EARLIER"})
        return real(request)

    monkeypatch.setattr(ex, "handle", competing_read)
    result = await send(ex)
    assert not result["ok"] and result["order_state"] == "not_sent"
    assert not ex.posts and journal.load_journal() == [{"ticker": "EARLIER"}]


async def test_lost_receipt_write_preserves_both_records_and_blocks_retry(ex, monkeypatch):
    real = ex.handle

    def competing_write(request):
        reply = real(request)
        if request.method == "POST":
            journal.append_decision({"ticker": "OTHER"})
        return reply

    monkeypatch.setattr(ex, "handle", competing_write)
    result = await send(ex)
    assert not result["ok"] and result["reason"] == "journal_failure"
    assert not result["journaled"] and result["order_id"] == "O-1"
    pending, other = journal.load_journal()
    assert pending["order_outcome"] == "outcome_unknown" and other == {"ticker":"OTHER"}
    assert pending["client_order_id"] == result["client_order_id"]
    ex.resting.clear()
    assert not (await send(ex))["ok"] and len(ex.posts) == 1


async def test_local_halt_can_never_be_recorded_as_an_exchange_fill(ex):
    exchange._halt_flag()
    with pytest.raises(KalshiAPIError, match="MANUAL_HALT"):
        await send(ex, "sell")
    assert not ex.posts
    assert all(r.get("voided") and not r.get("order_id") for r in journal.load_journal())


@pytest.mark.parametrize("route", ["fills", "settlements", "pending"])
async def test_older_reconciliation_cannot_replace_newer_rows_or_appends(ex, route):
    journal.append_decision({"ticker": "FIRST", "order_id": "ONE", "count": 1})
    snapshot = journal.load_journal()
    if route == "fills":
        changed, _ = journal.reconcile_fills(snapshot, [], set())
    elif route == "settlements":
        changed, _ = reconcile_outcomes(snapshot, [])
    else:
        changed, _ = await resolve_pending(snapshot, None)
    journal.append_decision({"ticker": "LATER"})
    prior = path.read_bytes()
    with pytest.raises(ValueError):
        journal.write_journal(changed)
    assert path.read_bytes() == prior


async def test_two_writers_with_same_length_cannot_erase_each_other(ex):
    journal.append_decision({"ticker": "FIRST", "count": 1})
    first = journal.load_journal()
    stale = journal.load_journal()
    first[0]["count"] = 2
    stale[0]["count"] = 3
    journal.write_journal(first)
    with pytest.raises(ValueError):
        journal.write_journal(stale)
    assert journal.load_journal() == first


async def test_damaged_line_is_preserved_on_reconciliation(ex):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = b'{"ticker":"FIRST"}\n{"partial":'
    path.write_bytes(data)
    snapshot = journal.load_journal()
    assert snapshot == [{"ticker": "FIRST"}]
    with pytest.raises(ValueError):
        journal.write_journal(snapshot)
    assert path.read_bytes() == data


async def test_only_read_only_terminal_evidence_clears_a_resting_order(ex):
    out = await send(ex)
    pending = journal.load_journal()
    terminal = {
        "ticker": "T-A", "order_id": out["order_id"], "client_order_id": out["client_order_id"],
        "book_side": "bid", "status": "canceled", "initial_count_fp": "2.00",
        "remaining_count_fp": "0.00", "fill_count_fp": "0.00",
        "yes_price_dollars": "0.4900", "no_price_dollars": "0.5100",
        "taker_fill_cost_dollars": "0.0000", "maker_fill_cost_dollars": "0.0000",
    }
    ex.resting.clear()
    for bad in ([], [dict(terminal, order_id="ANOTHER")], [dict(terminal, fill_count_fp="1.00")]):
        assert await resolve_pending(pending, FakeClient(live=bad)) == (pending, [])
        assert (await send(ex))["reason"] == "pending_order"
    assert len(ex.posts) == 1
    resolved, changes = await resolve_pending(pending, FakeClient(archived=[terminal]))
    assert changes and resolved[0]["voided"] is True
    journal.write_journal(resolved)
    second = await send(ex)
    assert second["ok"] and len(ex.posts) == 2
    assert second["client_order_id"] != out["client_order_id"]
    assert len(journal.load_journal()) == 2


async def test_reused_exchange_id_cannot_confirm_a_different_order(ex):
    journal.append_decision({"ticker": "T-B", "order_id": "O-1", "client_order_id": "EARLIER"})
    result = await send(ex)
    assert not result["ok"] and result["order_state"] == "review"
    before, pending = journal.load_journal()
    assert before["order_id"] == "O-1" and pending["order_id"] is None
    assert pending["order_outcome"] == "outcome_unknown" and len(ex.posts) == 1


def test_competing_processes_and_abrupt_exit_leave_one_claim(tmp_path):
    # Both processes start with the same missing journal. Simulate losing the
    # winner with no exception handlers or normal interpreter cleanup.
    script = """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from kalshi_toolbox.agent.journal_store import PendingOrder, reserve_order
try:
    reserve_order({"status":"pending", "client_order_id":sys.argv[2]}, Path("j.jsonl"), None)
except PendingOrder:
    sys.exit(0)
os._exit(42)
"""
    root = Path(__file__).resolve().parents[1]
    procs = [subprocess.Popen(
        [sys.executable, "-ISB", "-c", script, str(root), str(i)], cwd=tmp_path,
        env={k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ},
    ) for i in range(2)]
    try:
        assert sorted(p.wait(timeout=12) for p in procs) == [0, 42]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
    pending, = journal.load_journal(str(tmp_path / "j.jsonl"))
    assert journal.is_pending(pending) and pending["client_order_id"] in ("0", "1")


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422, 409, 429, 500])
@pytest.mark.parametrize("action", ["buy", "sell"])
async def test_only_a_definite_rejection_releases_the_reservation(ex, monkeypatch, action, status):
    real = ex.handle

    def refuse(request):
        if request.method == "POST":
            ex.posts.append(None)
            return httpx.Response(status, json={"error": "refused"})
        return real(request)

    monkeypatch.setattr(ex, "handle", refuse)
    definite = status in (400, 401, 403, 404, 422)
    if definite or status == 429:
        with pytest.raises(KalshiAPIError):
            await send(ex, action)
    else:
        assert (await send(ex, action))["order_state"] == "review"
    assert ex.posts
    row, = journal.load_journal()
    assert journal.is_pending(row) is not definite
    if definite:
        assert row["voided"] is True and row["voided_reason"] == "exchange rejected"
        assert row["client_order_id"]
    monkeypatch.setattr(ex, "handle", real)
    ex.markets["T-B"] = dict(ex.markets["T-A"])
    ex.positions["T-B"] = "10.00"
    after = await server.close("T-B", count=1, price=0.49, confirm=True)
    assert after["ok"] is definite
    if not definite:
        assert after["reason"] == "pending_order"
