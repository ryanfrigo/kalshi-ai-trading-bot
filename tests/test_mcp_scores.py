"""MCP scores reads the local score tables without creating, repairing or seeding them."""

from contextlib import closing
from pathlib import Path
import sqlite3
from unittest.mock import patch

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from kalshi_toolbox import mcp_server as server
from kalshi_toolbox.strategies import category_scorer as module

DB = "trading_system.db"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def snapshot():
    return {
        p.name: (p.lstat().st_mtime_ns, p.read_bytes()) for p in Path.cwd().iterdir() if p.is_file()
    }


def run(sql):
    with closing(sqlite3.connect(DB)) as db:
        db.executescript(sql)
        db.commit()


@pytest.fixture
async def sample(folder, monkeypatch):
    monkeypatch.setattr(module, "KNOWN_DATA", {})
    scorer = module.CategoryScorer()
    await scorer.initialize()
    await scorer.update_score("RED", False, -1)
    for _ in range(module.MIN_SAMPLES_FOR_SCORING):
        await scorer.update_score("GREEN", True, 0.25)
        await scorer.update_score("BLUE", True, 0.5)
    await scorer.force_block("GREEN")
    return scorer


@pytest.mark.parametrize("history_only", [False, True])
async def test_missing_scores_return_no_rows_and_create_no_files(folder, history_only):
    if history_only:
        run("CREATE TABLE trade_logs (private TEXT)")
    before = snapshot()
    with patch("kalshi_toolbox.clients.kalshi_client.KalshiClient", side_effect=AssertionError):
        assert await server.scores() == []
    assert snapshot() == before


async def test_saved_scores_preserve_the_block_rules_and_ignore_unrelated_columns(sample):
    expected = await sample.get_all_scores()
    run("ALTER TABLE category_scores ADD COLUMN notes TEXT DEFAULT 'PRIVATE TEXT'")
    before = snapshot()
    rows = await server.scores()
    assert rows == expected and len(rows) == 3
    by_name = {row["category"]: row for row in rows}
    assert not module.is_blocked(by_name["GREEN"]["score"])
    assert by_name["GREEN"]["blocked"] == by_name["GREEN"]["manual_block"] == 1
    assert by_name["BLUE"]["blocked"] == 0
    assert by_name["RED"]["blocked"] == 1
    assert "PRIVATE" not in str(rows) and snapshot() == before


async def test_empty_installed_tables_stay_empty_even_if_sample_categories_are_available(
    sample, monkeypatch
):
    run(
        "DELETE FROM category_scores; DELETE FROM category_manual_blocks; DELETE FROM category_trade_log"
    )
    monkeypatch.setattr(
        module,
        "KNOWN_DATA",
        {"EXAMPLE": {"wins": 1, "total": 2, "total_pnl": 1, "recent_trend": 0}},
    )
    before = snapshot()
    assert await server.scores() == []
    assert snapshot() == before


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE category_scores SET score = 101",
        "UPDATE category_scores SET score = 'PRIVATE TEXT'",
        "UPDATE category_scores SET total_pnl = 1e999",
        "UPDATE category_scores SET win_count = total_count + 1",
        "UPDATE category_scores SET total_count = -1",
        "UPDATE category_scores SET recent_trend = 1.01",
        "UPDATE category_scores SET last_updated = 'PRIVATE TEXT'",
        "UPDATE category_scores SET category = 'PRIVATE' || char(10) WHERE category = 'RED'",
        "UPDATE category_scores SET blocked = 2",
        "INSERT INTO category_manual_blocks VALUES ('MISSING')",
        "DROP TABLE category_manual_blocks",
        "ALTER TABLE category_scores RENAME TO old; CREATE VIEW category_scores AS SELECT * FROM old",
    ],
)
async def test_corrupt_or_partial_schema_is_withheld_without_a_migration(sample, change):
    run(change)
    before = snapshot()
    with pytest.raises(ToolError) as caught:
        await server.mcp.call_tool("scores", {})
    assert "Category scores unavailable" in str(caught.value)
    assert "PRIVATE" not in str(caught.value)
    assert snapshot() == before


@pytest.mark.parametrize("suffix", ["-journal", "-wal", "-shm"])
async def test_pending_database_is_not_opened_or_repaired(sample, suffix):
    Path(DB + suffix).write_bytes(b"PRIVATE")
    before = snapshot()
    with patch.object(sqlite3, "connect", side_effect=AssertionError) as connect:
        with pytest.raises(RuntimeError, match="Category scores unavailable"):
            await server.scores()
    connect.assert_not_called()
    assert snapshot() == before


async def test_database_replaced_mid_read_never_releases_old_scores(sample, monkeypatch):
    from kalshi_toolbox.utils import sqlite_snapshot

    original = sqlite_snapshot.snapshot_version
    reads = 0

    def change(path):
        nonlocal reads
        reads += 1
        if reads == 2:
            path.rename("previous")
            run("CREATE TABLE marker (x)")
        return original(path)

    monkeypatch.setattr(sqlite_snapshot, "snapshot_version", change)
    with pytest.raises(RuntimeError, match="Category scores unavailable"):
        await server.scores()
    assert reads == 2
