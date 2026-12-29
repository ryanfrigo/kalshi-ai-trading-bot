"""A package outside a checkout reads .env and the database from the working folder.

``kalshi-bot setup`` writes .env there, so the later commands have to look there too.
"""
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

READ = """
import argparse, asyncio, json
from kalshi_toolbox import cli, mcp_server
from kalshi_toolbox.config.settings import settings
assert "site" in cli.__file__
cli.cmd_history(argparse.Namespace(limit=5))
print("KEY", settings.api.kalshi_api_key)
print("MCP", json.dumps(asyncio.run(mcp_server.history(limit=5))))
"""


@pytest.fixture
def installed(tmp_path):
    """A copy of the package with no pyproject.toml beside it, and a working folder."""
    shutil.copytree(ROOT / "kalshi_toolbox", tmp_path / "site" / "kalshi_toolbox",
                    ignore=shutil.ignore_patterns("__pycache__"))
    work = tmp_path / "work"
    work.mkdir()
    (work / ".env").write_text("KALSHI_API_KEY=key-from-work-folder\n")

    def run(*args):
        env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "PYTHONPATH": str(tmp_path / "site")}
        return subprocess.run([sys.executable, *args], cwd=work, env=env, capture_output=True, text=True)

    return work, run


def test_key_and_history_come_from_the_working_folder(installed):
    work, run = installed
    con = sqlite3.connect(work / "trading_system.db")
    con.execute("CREATE TABLE trade_logs (id INTEGER PRIMARY KEY, market_id, side, entry_price, exit_price,"
                " quantity, pnl, entry_timestamp, exit_timestamp, rationale, strategy)")
    con.execute("INSERT INTO trade_logs (market_id, side, entry_price, exit_price, quantity, pnl,"
                " entry_timestamp, strategy) VALUES ('KXINSTALLED','YES',0.4,0.5,1,0.1,'2026-01-01','x')")
    con.commit()
    con.close()
    out = run("-c", READ)
    assert out.returncode == 0, out.stderr
    assert "KEY key-from-work-folder" in out.stdout
    assert "No trading database found." not in out.stdout
    assert out.stdout.count("KXINSTALLED") == 2, out.stdout  # cli history and MCP history


def test_health_finds_the_env_file_that_setup_wrote(installed):
    _, run = installed
    # KalshiClient is stubbed, so this makes no request.
    out = run("-c", "import argparse\n"
              "from unittest.mock import AsyncMock, patch\n"
              "from kalshi_toolbox import cli\n"
              "with patch('kalshi_toolbox.clients.kalshi_client.KalshiClient', return_value=AsyncMock()):\n"
              "    try: cli.cmd_health(argparse.Namespace())\n"
              "    except SystemExit: pass\n")
    assert "[PASS] .env file exists" in out.stdout, out.stdout + out.stderr
    assert "[PASS] KALSHI_API_KEY is set" in out.stdout


def test_mcp_scores_ignores_the_folder_the_client_started_in(tmp_path, monkeypatch):
    import asyncio

    from kalshi_toolbox import mcp_server
    from kalshi_toolbox.utils import paths

    root, elsewhere = tmp_path / "root", tmp_path / "elsewhere"
    root.mkdir()
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(paths, "project_root", lambda: root)
    asyncio.run(mcp_server.scores())
    assert (root / "trading_system.db").exists()
    assert list(elsewhere.iterdir()) == []
