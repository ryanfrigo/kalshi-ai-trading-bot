"""Never credit a different fictional position with a stale public reply."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.paper import runner, tracker
from kalshi_toolbox.paper.signals import ScanError


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "example.db"
    monkeypatch.setattr(tracker, "DB_PATH", str(path))
    tracker.log_signal("DEMO-ABC", "Fictional", "YES", 0.48, 0.75, "note")
    client = AsyncMock()
    monkeypatch.setattr(runner, "PublicMarkets", lambda: client)
    return path, client


def reply(ticker):
    return {
        "market": {
            "ticker": ticker,
            "status": "finalized",
            "result": "yes",
            "settlement_ts": datetime.now(timezone.utc).isoformat(),
        }
    }


def amend(change):
    with closing(tracker.get_connection()) as conn, conn:
        conn.execute("UPDATE signals SET " + change + " WHERE id=1")


@pytest.mark.parametrize(
    "change",
    [
        "market_id='OTHER'",
        "market_title='Edited'",
        "side='NO'",
        "entry_price=0.41",
        "confidence=0.98",
        "reasoning='revised'",
        "strategy='edited'",
        "timestamp='2020-01-01T00:00:00Z'",
        "id=2",
        "outcome='loss', pnl=-0.48",
    ],
)
async def test_row_changes_while_awaiting_a_market_never_inherit_its_payout(ledger, change):
    _, client = ledger
    snapshot = []

    async def edit(ticker):
        assert ticker == "DEMO-ABC"
        amend(change)
        snapshot.extend(tracker.get_all_signals())
        return reply(ticker)

    client.get_market.side_effect = edit
    with pytest.raises(ScanError, match="could not be verified"):
        await runner.check_settlements(strict=True)
    assert tracker.get_all_signals() == snapshot
    client.close.assert_awaited_once()


@pytest.mark.parametrize("swap", ["replace", "switch", "remove"])
async def test_ledger_change_during_read_never_writes_a_replacement(ledger, swap, monkeypatch):
    path, client = ledger
    original = path.read_bytes()
    other = path.with_name("other.db")

    async def edit(ticker):
        if swap == "remove":
            path.rename(other)
        else:
            copyfile(path, other)
            if swap == "replace":
                other.replace(path)
            else:
                monkeypatch.setattr(tracker, "DB_PATH", str(other))
        return reply(ticker)

    client.get_market.side_effect = edit
    with pytest.raises(ScanError):
        await runner.check_settlements(strict=True)
    assert Path(tracker.DB_PATH).exists() == (swap != "remove")
    for p in (path, other):
        if p.exists():
            assert p.read_bytes() == original


@pytest.mark.parametrize(
    "change",
    [
        "side='maybe'",
        "entry_price=0",
        "entry_price=1",
        "entry_price='oops'",
        "pnl=0",
        "settlement_price=1",
        "settled_at='2020-01-01T00:00:00Z'",
    ],
)
async def test_an_inconsistent_pending_row_is_never_overwritten(ledger, change):
    _, client = ledger
    amend(change)
    before = tracker.get_pending_signals()
    client.get_market.side_effect = reply
    with pytest.raises(ScanError):
        await runner.check_settlements(strict=True)
    assert tracker.get_pending_signals() == before


async def test_unrelated_signal_is_not_lost_or_settled_early(ledger):
    _, client = ledger

    def append(ticker):
        tracker.log_signal("DEMO-DEF", "Also fictional", "NO", 0.6, 0.65, "note")
        return reply(ticker)

    client.get_market.side_effect = append
    assert await runner.check_settlements(strict=True) == 1
    assert [r["market_id"] for r in tracker.get_pending_signals()] == ["DEMO-DEF"]
    client.get_market.side_effect = reply
    assert await runner.check_settlements(strict=True) == 1
    assert not tracker.get_pending_signals()
    assert sorted(r["pnl"] for r in tracker.get_all_signals()) == [-0.6, 0.52]


def test_settlement_refuses_a_damaged_ledger_with_two_rows_at_the_same_id(ledger):
    path, _ = ledger
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE snapshot AS SELECT * FROM signals")
        db.execute("DROP TABLE signals")
        db.execute("ALTER TABLE snapshot RENAME TO signals")
        db.execute("INSERT INTO signals SELECT * FROM signals")
    before = tracker.get_pending_signals()
    assert len(before) == 2
    with pytest.raises(ValueError):
        tracker.settle_signal(1, 1)
    assert tracker.get_pending_signals() == before


def test_writer_lock_spans_the_recheck_and_the_update(ledger, monkeypatch):
    path, _ = ledger
    original = tracker.check_pending
    checked = []

    def try_write(row):
        with closing(sqlite3.connect(path, timeout=0)) as other:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.execute("BEGIN IMMEDIATE")
        checked.append(row["id"])
        original(row)

    monkeypatch.setattr(tracker, "check_pending", try_write)
    assert tracker.settle_signal(1, 1)
    assert checked == [1]


@pytest.mark.parametrize(
    "signal,void", [(True, False), (1.0, False), ("1", False), (1, "false"), (1, 1)]
)
def test_ambiguous_id_or_void_flag_does_not_settle_another_signal(ledger, signal, void):
    before = tracker.get_pending_signals()
    with pytest.raises(ValueError):
        tracker.settle_signal(signal, 1, void=void)
    assert tracker.get_pending_signals() == before
