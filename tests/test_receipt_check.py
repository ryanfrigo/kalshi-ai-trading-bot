"""An inactive SQLite copy can be reviewed without any configured account."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from kalshi_toolbox import cli
from tests.test_exit_intents import accepted, open_case, read, run
from tests.test_exit_recovery import pending, review


def inspect(path):
    from kalshi_toolbox.agent.receipt_check import check_database

    return check_database(path)


def edit(path, sql, params=()):
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute(sql, params)
    finally:
        db.close()


def launch(path, code, *, explain=False, human=False):
    root = Path(cli.__file__).resolve().parents[1]
    script = """
import os,sys
sys.path.insert(0,sys.argv.pop(1))
def guard(event, args):
    if event.startswith('socket.') or event in ('os.system','subprocess.Popen'):
        raise AssertionError(event)
    if event == 'open' and (str(args[0]).endswith('.env') or args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)):
        raise AssertionError('unexpected access')
sys.addaudithook(guard)
from kalshi_toolbox.cli import main
try:
    main()
finally:
    assert 'kalshi_toolbox.clients.kalshi_client' not in sys.modules
    assert 'kalshi_toolbox.config.settings' not in sys.modules
"""
    before = {
        p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in path.parent.iterdir() if p.is_file()
    }
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            script,
            str(root),
            "checkup",
            "--database",
            str(path),
            *([] if human else ["--json"]),
            *(["--explain"] if explain else []),
        ],
        capture_output=True,
        text=True,
        timeout=10,
        cwd=path.parent,
        env={"HOME": str(path.parent), "PATH": os.defpath},
    )
    assert result.returncode == code, result.stderr
    assert not result.stderr
    assert before == {
        p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in path.parent.iterdir() if p.is_file()
    }
    assert not any(
        i in result.stdout for i in (str(path), ".db", "FICTION", "fiction-order", "0.62")
    )
    if human:
        return result.stdout
    report = json.loads(result.stdout)
    assert report["scope"] == "local_receipts" and report["coverage_verified"] is False
    assert report["review_required"] == bool(code)
    fields = {"scope", "coverage_verified", "review_required", "issues"}
    if explain:
        assert set(report) == fields | {"reasons"}
        assert list(report["reasons"]) == report["issues"]
        return report["reasons"]
    assert set(report) == fields
    return report["issues"]


@pytest.mark.asyncio
async def test_preview_of_a_lost_ack_uses_no_client_and_a_resolution_changes_the_flag(tmp_path):
    db, position, history = await pending(tmp_path)
    path = Path(db.db_path)
    (tmp_path / ".env").write_bytes(b"\xff")
    assert launch(path, 1) == ["exits"]
    assert await review(db, position, history) == "closed"
    assert launch(path, 0) == []
    assert all(method == "GET" for method, _, _ in history.requests)


@pytest.mark.parametrize("kind", ["absent", "busy", "link", "alias", "broken", "empty"])
def test_unavailable_copy_does_not_create_repair_or_open_an_alternative(tmp_path, kind):
    path = tmp_path / "test.db"
    good = tmp_path / "trading_system.db"
    edit(good, "CREATE TABLE demo (a TEXT)")
    if kind == "busy":
        path.write_bytes(good.read_bytes())
        path.with_name("test.db-wal").write_bytes(b"x")
    elif kind == "link":
        path.symlink_to(good)
    elif kind == "alias":
        os.link(good, path)
    elif kind == "broken":
        path.write_bytes(b"broken")
    elif kind == "empty":
        path.write_bytes(good.read_bytes())
    assert launch(path, 1) == ["database"]


@pytest.mark.asyncio
@pytest.mark.parametrize("column", ["client_order_id", "order_id"])
async def test_one_identity_cannot_support_both_an_entry_and_exit(tmp_path, column):
    db, _, _ = case = await open_case(tmp_path / "sample.db")
    await run(case)
    [row] = read(db)
    path = Path(db.db_path)
    edit(
        path,
        """
        INSERT INTO entry_receipts
        (position_id, client_order_id, market_id, side, requested_count, limit_cents,
         state, order_id, fill_count, average_price, average_fee)
        VALUES (1, 'entry', 'FICTION', 'YES', 10, 40, 'filled', 'buy', '10', '0.40', '0.01')
    """,
    )
    assert inspect(path) == []
    edit(path, f"UPDATE entry_receipts SET {column} = ?", (row[column],))
    assert inspect(path) == ["exits"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "table,field",
    [("exit_receipts", "fees"), ("exit_fills", "quantity"), ("entry_receipts", "average_fee")],
)
async def test_missing_columns_need_review_even_with_no_receipts(tmp_path, table, field):
    path = tmp_path / "sample.db"
    await open_case(path)
    assert inspect(path) == []
    edit(path, f"ALTER TABLE {table} RENAME COLUMN {field} TO unsupported")
    assert inspect(path) == ["entries" if table == "entry_receipts" else "exits"]


@pytest.mark.asyncio
@pytest.mark.parametrize("table,code", [("exit_receipts", "exits"), ("entry_receipts", "entries")])
async def test_copied_tables_missing_constraints_do_not_mask_reused_ids(tmp_path, table, code):
    db, _, _ = case = await open_case(tmp_path / "sample.db")
    await run(case)
    path = Path(db.db_path)
    edit(
        path,
        """
        INSERT INTO entry_receipts
        (position_id, client_order_id, market_id, side, requested_count, limit_cents,
         state, order_id, fill_count, average_price, average_fee)
        VALUES (1, 'entry', 'FICTION', 'YES', 10, 40, 'filled', 'buy', '10', '0.40', '0.01')
    """,
    )
    edit(path, f"ALTER TABLE {table} RENAME TO prior")
    edit(path, f"CREATE TABLE {table} AS SELECT * FROM prior UNION ALL SELECT * FROM prior")
    assert inspect(path) == [code]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "choice", ["pending", "resting", "no fee", "null fee", "verified", "zero", "rejected"]
)
async def test_local_disposition_and_fee_are_both_required(tmp_path, choice):
    from kalshi_toolbox.clients.kalshi_client import KalshiOrderBlocked

    db, position, exchange = case = await open_case(tmp_path / "example.db")

    def answer(kwargs):
        if choice == "pending":
            return None
        if choice == "rejected":
            raise KalshiOrderBlocked("fiction")
        if choice == "resting":
            return accepted(kwargs, fill_count="1", remaining_count="9")
        if choice == "null fee":
            return accepted(kwargs, average_fee_paid=None)
        reply = accepted(kwargs)
        if choice in ("no fee", "zero"):
            del reply["order"]["average_fee_paid"]
        if choice == "zero":
            del reply["order"]["average_fill_price"]
            reply["order"].update(fill_count="0", status="canceled")
        return reply

    exchange.send = answer
    await run(case)
    [saved] = read(db)
    expected = {
        "no fee": "terminal",
        "zero": "terminal",
        "verified": "terminal",
        "null fee": "pending",
        "resting": "pending",
    }
    assert saved["state"] == expected.get(choice, choice)
    path = Path(db.db_path)
    before = path.read_bytes()
    assert inspect(path) == (
        ["exits"] if choice in ("pending", "resting", "no fee", "null fee") else []
    )
    assert before == path.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "UPDATE positions SET exit_order_id = 'outside'",
        "UPDATE positions SET exit_request_id = 'absent'",
        "UPDATE positions SET exit_order_read_failures = 1",
        "UPDATE exit_receipts SET order_id = 'coid:unverified'",
        "UPDATE exit_receipts SET ioc = NULL",
        "UPDATE exit_receipts SET remaining = '0.01'",
        "UPDATE exit_receipts SET filled = '10.01'",
        "UPDATE exit_receipts SET starting_quantity = '9.99'",
        "UPDATE exit_receipts SET client_order_id = 'altered'",
        "UPDATE exit_receipts SET proceeds = '5.99999999'",
        "UPDATE exit_receipts SET fees = '0.000000001'",
        "UPDATE exit_receipts SET fees = NULL",
        "UPDATE exit_receipts SET position_id = 9",
        "UPDATE exit_receipts SET market_id = 'ANOTHER'",
        "UPDATE exit_receipts SET requested_count = '0'",
    ],
)
async def test_inconsistent_terminal_snapshot_requires_manual_review(tmp_path, change):
    db, _, _ = case = await open_case(tmp_path / "sample.db")
    await run(case)
    path = Path(db.db_path)
    assert inspect(path) == []
    edit(path, change)
    assert inspect(path) == ["exits"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "DELETE FROM exit_fills",
        "UPDATE exit_fills SET fill_id='other'",
        "UPDATE exit_fills SET trade_id='substituted'",
        "UPDATE exit_fills SET is_taker=1-is_taker",
        "UPDATE exit_fills SET fee='0.8888'",
        "UPDATE exit_fills SET quantity='9.99'",
        "UPDATE exit_fills SET price='0.5999'",
        "UPDATE exit_fills SET created='fake'",
        "UPDATE exit_fills SET trade_id=''",
        "UPDATE exit_fills SET order_id='wrong'",
        "UPDATE exit_fills SET client_order_id='other'",
        "UPDATE exit_receipts SET proceeds='7.11'",
        "UPDATE exit_receipts SET fees='0.777'",
    ],
)
async def test_individual_fills_must_agree_with_their_cumulative_sale(tmp_path, change):
    db, held, source = await pending(tmp_path, side="NO")
    assert await review(db, held, source) == "closed"
    path = Path(db.db_path)
    assert inspect(path) == []
    edit(path, change)
    assert inspect(path) == ["exits"]


@pytest.mark.asyncio
async def test_direct_acknowledgement_requires_no_fill_attachment(tmp_path):
    db, _, _ = case = await open_case(tmp_path / "direct.db")
    assert await run(case)
    path = Path(db.db_path)
    [row] = read(db)
    assert row["fill_evidence"] == "aggregate"
    assert launch(path, 0) == []
    edit(path, "UPDATE exit_receipts SET fill_evidence='v1:1:unknown'")
    assert launch(path, 1) == ["exits"]


@pytest.mark.asyncio
async def test_no_migration_or_backfill_during_legacy_copy_review(tmp_path):
    db, held, src = await pending(tmp_path)
    assert await review(db, held, src) == "closed"
    path = Path(db.db_path)
    [row] = read(db)
    assert row["fill_evidence"].startswith("v1:1:")
    if sqlite3.sqlite_version_info >= (3, 35):
        edit(path, "ALTER TABLE exit_receipts DROP COLUMN fill_evidence")
    else:
        edit(path, "ALTER TABLE exit_receipts RENAME COLUMN fill_evidence TO unused")
    assert launch(path, 0) == []
    assert "fill_evidence" not in read(db)[0]
    await db.initialize()
    await db.initialize()
    assert read(db)[0]["fill_evidence"] == "legacy"
    assert launch(path, 0) == []
    edit(path, "UPDATE exit_fills SET fee='1.00'")
    assert launch(path, 1) == ["exits"]
