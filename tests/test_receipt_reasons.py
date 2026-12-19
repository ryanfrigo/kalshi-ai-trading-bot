"""Fixed diagnostic reasons for an inactive copy. All values are invented."""
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox import cli
from tests.test_exit_intents import open_case, run
from tests.test_exit_recovery import pending, review
from tests.test_receipt_check import edit, launch, inspect
from tests.test_receipt_inventory import add_entry, record_partials


def test_an_explanation_must_never_fall_back_to_account_mode(tmp_path, monkeypatch, capsys):
    from kalshi_toolbox.agent import checkup

    account = AsyncMock()
    monkeypatch.setattr(checkup, "run_checkup", account)
    monkeypatch.chdir(tmp_path)
    args = cli.build_parser().parse_args(["checkup", "--explain"])
    with pytest.raises(SystemExit) as stopped:
        args.func(args)
    assert stopped.value.code == 2
    assert "--explain requires --database" in capsys.readouterr().err
    account.assert_not_awaited()
    assert not list(tmp_path.iterdir())


def test_unavailable_or_incomplete_copy_never_names_itself(tmp_path):
    path = tmp_path / "internal-only.db"
    assert launch(path, 1, explain=True) == {"database": "copy_unavailable"}
    edit(path, "CREATE TABLE private_note (text TEXT)")
    assert launch(path, 1, explain=True) == {"database": "schema_incomplete"}


@pytest.mark.parametrize(
    "edit_sql,expected",
    [
        ("UPDATE entry_receipts SET state='pending'", "entry_pending"),
        ("UPDATE entry_receipts SET state='review'", "entry_review"),
        ("UPDATE entry_receipts SET average_fee=NULL", "entry_fee"),
        ("UPDATE entry_receipts SET average_fee='secret'", "entry_record"),
        ("UPDATE entry_receipts SET position_id=0", "entry_identity"),
        ("UPDATE entry_receipts SET average_price='0.41'", "entry_position"),
    ],
)
async def test_entry_reasons_distinguish_disposition_fees_and_position(
    tmp_path, edit_sql, expected
):
    path = tmp_path / "hidden.db"
    await open_case(path)
    add_entry(path)
    assert launch(path, 0, explain=True) == {}
    edit(path, edit_sql)
    assert launch(path, 1, explain=True) == {"entries": expected}
    assert launch(path, 1) == ["entries"]


async def test_reasons_follow_recovery_without_exposing_a_fill(tmp_path):
    db, position, history = await pending(tmp_path)
    path = Path(db.db_path)
    (tmp_path / ".env").write_bytes(bytes([255]))
    assert launch(path, 1, explain=True) == {"exits": "exit_pending"}
    assert await review(db, position, history) == "closed"
    assert launch(path, 0, explain=True) == {}
    edit(path, "DELETE FROM exit_fills")
    assert launch(path, 1, explain=True) == {"exits": "exit_fills"}


@pytest.mark.parametrize(
    "sql,code",
    [
        ("UPDATE exit_receipts SET fees=NULL", "exit_fee"),
        ("UPDATE exit_receipts SET state='resting'", "exit_resting"),
        ("UPDATE positions SET exit_request_id='unknown'", "exit_reference"),
        ("UPDATE exit_receipts SET order_id='fictional-purchase'", "exit_identity"),
        ("UPDATE exit_receipts SET limit_cents=99", "exit_record"),
    ],
)
async def test_exits_explain_the_first_blocker(tmp_path, sql, code):
    path = tmp_path / "sensitive.db"
    case = await open_case(path)
    add_entry(path)
    assert await run(case)
    edit(path, sql)
    assert inspect(path) == ["exits"]
    assert launch(path, 1, explain=True) == {"exits": code}


async def test_missing_fee_and_disputed_inventory_are_separate_and_private(tmp_path):
    path = tmp_path / "hidden-fills.db"
    case = await open_case(path)
    add_entry(path)
    await record_partials(case)
    edit(path, "UPDATE positions SET quantity=7.21, rationale='private marker'")
    edit(path, "UPDATE entry_receipts SET average_fee=NULL")
    assert launch(path, 1, explain=True) == {"entries": "entry_fee", "exits": "exit_inventory"}
    text = launch(path, 1, explain=True, human=True)
    assert "entry_fee" in text and "exit_inventory" in text
    assert "private marker" not in text and "7.21" not in text and "hidden-fills" not in text
    assert "first" in text.lower() and "order" in text.lower()
    assert "entry_fee" not in launch(path, 1, human=True)


async def test_recheck_uses_one_coherent_snapshot_and_reports_fixed_labels(tmp_path, monkeypatch):
    from kalshi_toolbox.agent import receipt_check

    path = tmp_path / "do-not-print.db"
    await open_case(path)
    add_entry(path)
    edit(path, "UPDATE entry_receipts SET average_fee=NULL")
    original = receipt_check.read_snapshot
    reads = []

    def observed(path, callback):
        reads.append(path)
        return original(path, callback)

    monkeypatch.setattr(receipt_check, "read_snapshot", observed)
    result = receipt_check.receipt_findings(path)
    assert result == {"entries": "entry_fee"}
    assert set(result.values()) <= set(receipt_check.REASONS)
    assert reads == [path]


async def test_a_late_sidecar_suppresses_partial_explanations(tmp_path, monkeypatch):
    from kalshi_toolbox.agent import receipt_check

    path = tmp_path / "unstable.db"
    await open_case(path)
    add_entry(path)
    edit(path, "UPDATE entry_receipts SET state='pending'")
    review_copy = receipt_check._review

    def moving(conn):
        result = review_copy(conn)
        assert result == {"entries": "entry_pending"}
        Path(str(path) + "-wal").write_bytes(b"simulated change")
        return result

    monkeypatch.setattr(receipt_check, "_review", moving)
    assert receipt_check.receipt_findings(path) == {"database": "copy_unavailable"}
