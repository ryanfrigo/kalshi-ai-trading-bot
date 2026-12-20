"""Inject a competing writer during the client's wait using the in-memory transport."""

import asyncio
import json
from contextlib import contextmanager
from unittest.mock import patch

import pytest

import kalshi_toolbox.mcp_server as server
from kalshi_toolbox.clients.kalshi_client import KalshiClient, KalshiOrderBlocked
from tests import test_mcp_mutating as fixtures
from tests.test_guarded_portfolio import populate

ex = fixtures.ex


@contextmanager
def during_wait(change):
    request = KalshiClient._make_authenticated_request
    pending = False
    applied = []

    async def transport(self, method, endpoint, *args, **kwargs):
        nonlocal pending
        pending = method == "POST"
        return await request(self, method, endpoint, *args, **kwargs)

    async def pause(_seconds):
        if pending and not applied:
            [line] = fixtures._journal_lines()
            assert json.loads(line)["status"] == "pending"
            applied.append(True)
            change()

    with (
        patch.object(KalshiClient, "_make_authenticated_request", transport),
        patch("kalshi_toolbox.clients.kalshi_client.asyncio.sleep", pause),
    ):
        yield
    assert applied == [True]


async def submit(action):
    args = {"side": "yes"} if action == "trade" else {}
    return await getattr(server, action)(ticker="T-A", count=1, confirm=True, **args)


@pytest.mark.parametrize("action", ["trade", "close"])
@pytest.mark.parametrize(
    "what",
    ["sibling", "selected", "event", "working", "duplicate", "unidentified", "foreign", "balance"],
)
async def test_last_pause_cannot_hide_a_competing_account_change(ex, action, what):
    populate(ex)
    ex.positions["T-A"] = "3.00"

    def change():
        if what == "sibling":
            ex.positions["SIBLING"] = "1.00"
        elif what == "selected":
            ex.positions["T-A"] = "3.01"
        elif what == "event":
            ex.event_positions[0]["event_exposure_dollars"] = "0.77"
        elif what == "working":
            ex.resting[0]["order_id"] = "replaced"
        elif what == "duplicate":
            ex.resting.append(dict(ex.resting[0]))
        elif what == "unidentified":
            ex.positions["SIBLING"] = "bad"
        elif what == "foreign":
            ex.resting[0]["subaccount_number"] = 1
        else:
            ex.balance -= 1

    with during_wait(change), pytest.raises(KalshiOrderBlocked) as held:
        await submit(action)
    assert str(held.value) == (
        "ENTRY_EXPOSURE_CHANGED" if action == "trade" else "EXIT_QUANTITY_CHANGED"
    )
    assert ex.gets_only() and not ex.posts
    [line] = fixtures._journal_lines()
    record = json.loads(line)
    assert record["status"] == "rejected" and record.get("order_id") is None
    assert "SIBLING" not in line and "replaced" not in line
    assert not any("historical" in path for _, path, _ in ex.log)


@pytest.mark.parametrize("action", ["trade", "close"])
async def test_stable_recheck_finishes_before_signing_and_stays_private(ex, action):
    populate(ex)
    ex.positions["T-A"] = "3.00"
    seen = []
    signing = []

    def begin():
        seen.append(len(ex.log))

    def sign(self, timestamp, method, endpoint):
        if method == "POST":
            signing.append(len(ex.log))
        return "test"

    with during_wait(begin), patch.object(KalshiClient, "_sign_request", sign):
        result = await submit(action)
    assert result["ok"] and len(ex.posts) == 1
    first, last = seen[0], signing[0]
    assert signing == [len(ex.log) - 1]
    assert [path.split("/")[-1] for method, path, _ in ex.log[first:last] if method == "GET"] == [
        "positions",
        "orders",
        "balance",
    ]
    exposed = json.dumps([ex.posts, result, fixtures._journal_lines()])
    assert not any(
        key in exposed for key in ("guarded_account", "SIBLING", "orders_key", "positions_key")
    )


@pytest.mark.parametrize("action", ["trade", "close"])
@pytest.mark.parametrize("fail", ["timeout", "cancel"])
async def test_failed_last_read_never_retries_or_forgets_the_reservation(ex, action, fail):
    populate(ex)
    ex.positions["T-A"] = "3.00"
    final = False
    original = KalshiClient.get_positions

    def begin():
        nonlocal final
        final = True

    async def positions(self, **kwargs):
        if final:
            if fail == "timeout":
                raise TimeoutError("untrusted response text")
            raise asyncio.CancelledError
        return await original(self, **kwargs)

    error = asyncio.CancelledError if fail == "cancel" else KalshiOrderBlocked
    with (
        during_wait(begin),
        patch.object(KalshiClient, "get_positions", positions),
        pytest.raises(error),
    ):
        await submit(action)
    assert ex.gets_only() and not ex.posts
    [line] = fixtures._journal_lines()
    assert "untrusted" not in line
    assert json.loads(line)["status"] == ("pending" if fail == "cancel" else "rejected")
    assert not any("historical" in path for _, path, _ in ex.log)

    if fail == "cancel":
        # Each MCP call constructs a fresh client. Neither route can reuse
        # the allocation while an interrupted request is still unresolved.
        calls = list(ex.log)
        for route in ("trade", "close"):
            result = await submit(route)
            assert not result["ok"] and result["reason"] == "pending_order"
        assert fixtures._journal_lines() == [line] and ex.log == calls


@pytest.mark.parametrize("action", ["trade", "close"])
@pytest.mark.parametrize("issue", ["halt", "quote", "intent"])
async def test_local_checks_are_still_after_the_last_remote_read(ex, action, issue, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from kalshi_toolbox.utils import market_quote

    populate(ex)
    ex.positions["T-A"] = "3.00"
    clock = 100.0
    monkeypatch.setattr(market_quote, "time", SimpleNamespace(monotonic=lambda: clock))
    started = False
    original = KalshiClient.get_balance

    def start():
        nonlocal started
        started = True

    async def balance(self):
        nonlocal clock
        reply = await original(self)
        if started:
            if issue == "halt":
                fixtures._halt_flag("private reason")
            elif issue == "quote":
                clock += market_quote.FRESH_SECONDS + 1
            else:
                journal = Path("data/runtime/decision_journal.jsonl")
                row = json.loads(journal.read_text())
                journal.write_text(json.dumps(dict(row, count=True)) + "\n")
        return reply

    codes = {
        "halt": "RISK_HALT: MANUAL_HALT",
        "quote": "MARKET_STALE",
        "intent": "RESERVATION_CHANGED",
    }
    with (
        during_wait(start),
        patch.object(KalshiClient, "get_balance", balance),
        pytest.raises(KalshiOrderBlocked) as exc,
    ):
        await submit(action)
    assert str(exc.value) == codes[issue]
    assert ex.gets_only() and not ex.posts
    [line] = fixtures._journal_lines()
    row = json.loads(line)
    assert row["status"] == ("pending" if issue == "intent" else "rejected")
    assert "private reason" not in line
    assert not any("historical" in path for _, path, _ in ex.log)
