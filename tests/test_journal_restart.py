"""Process death at journal boundaries. Only a recording fake sees an order."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from kalshi_toolbox.agent import request_index, submissions, toolbelt
from kalshi_toolbox.agent.attribution import review_sources
from kalshi_toolbox.agent.journal import write_journal
from kalshi_toolbox.agent.pending import resolve_pending
from kalshi_toolbox.utils import records
from tests.test_agent_toolbelt import _FillClient, _submit
from tests.test_request_transitions import _receipt

# Launch outside the checkout, with no inherited credentials or dotenv reads.
# The abrupt exit belongs to this disposable interpreter, never the test runner.
_CHILD = """
import asyncio, os, sys
import dotenv

def offline(event, args):
    if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
        raise RuntimeError("No network in crash rehearsal")

sys.addaudithook(offline)
dotenv.load_dotenv = lambda *args, **kwargs: False
sys.path.insert(0, sys.argv[1])
from tests.test_journal_restart import _interrupt
asyncio.run(_interrupt(sys.argv[2], sys.argv[3], lambda: os._exit(81)))
"""


async def _interrupt(action, point, stop):
    root = Path.cwd()
    ledger = root / "j.jsonl"
    append = submissions.append_locked
    install = records._install

    def save(path, rows):
        append(path, rows)
        if (point == "intent" and path == ledger) or (
            point == "index" and path == request_index.index_path(ledger)
        ):
            stop()

    def commit(path, tmp, before):
        if path == ledger and point == "before_replace":
            stop()
        install(path, tmp, before)
        if path == ledger and point == "after_replace":
            stop()

    class Exchange(_FillClient):
        async def place_order(self, **kwargs):
            assert kwargs["guarded_intent"]() is True
            if point == "before_attempt":
                stop()
            # The marker records the one simulated call independently of the journal.
            with (root / "attempt").open("x", encoding="ascii") as evidence:
                evidence.write(kwargs["client_order_id"])
                evidence.flush()
                os.fsync(evidence.fileno())
            if point == "after_attempt":
                stop()
            return await super().place_order(**kwargs)

    with pytest.MonkeyPatch.context() as patches:
        patches.setattr(submissions, "append_locked", save)
        patches.setattr(records, "_install", commit)
        await _submit(action, Exchange({"order_id": "accepted"}), root)
    raise AssertionError("Test did not reach the interruption point")


async def _recover(ledger, row):
    # Same market, direction, price and quantity. Neither the matching terms
    # nor the later discovery of a manual order can release the pending ID.
    evidence = dict(
        _receipt(row["action"], "1.25"),
        ticker=row["ticker"],
        client_order_id=row["client_order_id"],
        order_id="accepted",
    )
    manual = dict(evidence, order_id="manual")
    del manual["client_order_id"]

    class History:
        archived = []

        async def get_orders(self, **params):
            return {"orders": [manual], "cursor": ""}

        async def get_historical_orders(self, **params):
            return {"orders": self.archived, "cursor": ""}

    history = History()
    assert await resolve_pending([row], history) == ([row], [])
    history.archived = [dict(evidence, order_id="manual")]
    assert await resolve_pending([row], history) == ([row], [])
    history.archived = [evidence]
    changed, changes = await resolve_pending([row], history)
    assert len(changes) == 1 and len(changed) == 1
    assert changed[0]["order_id"] == "accepted" and changed[0]["count"] == 1.25
    write_journal(changed, str(ledger), expected=[row])
    saved = submissions.read_submission_rows(ledger)
    assert saved == changed
    assert await resolve_pending(saved, history) == (saved, [])
    part = dict(ticker=row["ticker"], book_side="ask", count_fp="1.25")
    fills = [dict(part, order_id=x, fill_id="fill-" + x) for x in ("accepted", "manual")]
    unknown = review_sources(fills, saved, [])
    assert unknown["review_required"] and "unassigned" in unknown["issues"]
    report = review_sources(fills, saved, [{"order_id": "manual"}])
    assert sorted(report["observed"]) == ["journal_linked", "manual_confirmed"]
    assert report["review_required"] and report["issues"] == ["mixed"]


@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize(
    "point",
    [
        "intent",
        "index",
        "before_attempt",
        "after_attempt",
        "before_replace",
        "after_replace",
    ],
)
async def test_restart_after_abrupt_exit(tmp_path, monkeypatch, action, point):
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}
    env.update(HOME=str(tmp_path), KALSHI_RUNTIME_DIR=str(tmp_path / "runtime"))
    child = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            _CHILD,
            str(Path(__file__).resolve().parents[1]),
            action,
            point,
        ],
        cwd=tmp_path,
        env=env,
        timeout=30,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert child.returncode == 81, child.stderr[-800:]
    ledger = tmp_path / "j.jsonl"
    index = request_index.index_path(ledger)
    (row,) = records.read_records(ledger)
    key = row["client_order_id"]
    assert row["action"] == action and key
    attempt = tmp_path / "attempt"
    if point in ("after_attempt", "before_replace", "after_replace"):
        assert attempt.read_text(encoding="ascii") == key
    else:
        assert not attempt.exists()
    if point == "intent":
        assert not index.exists()
    else:
        assert records.read_records(index) == [request_index.entry(row)]

    def snapshot():
        return [f.read_bytes() if f.exists() else None for f in (ledger, index)]

    before = snapshot()
    if point == "after_replace":
        # A durable acknowledgement binds this ID. It does not prove a fill.
        assert row["order_id"] == "accepted" and "status" not in row and row.get("outcome") is None
        assert submissions.read_submission_rows(ledger) == [row]
        monkeypatch.setattr(toolbelt, "uuid", SimpleNamespace(uuid4=lambda: key))
    else:
        assert row["status"] == "pending" and row["order_id"] is None
    for route in ("buy", "sell"):
        client = _FillClient({"order_id": "unexpected"})
        result = await _submit(route, client, tmp_path)
        assert not result["ok"] and not client.placed
        assert result["reason"] == (
            "journal_conflict" if point == "after_replace" else "pending_order"
        )
        assert snapshot() == before
    if point in ("after_attempt", "before_replace"):
        await _recover(ledger, row)
        assert index.read_bytes() == before[1]
