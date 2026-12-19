"""Fictional ledgers only. Never query the checkout or the operator's accounts."""
from contextlib import closing
from pathlib import Path
import os
import sqlite3

import pytest

from kalshi_toolbox import cli

NAME = "trading_system.db"
BAD = "PRIVATE-SOURCE"


def create(path, ticker=BAD, pnl=1.25):
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            """CREATE TABLE trade_logs (
            market_id TEXT, side TEXT, entry_price REAL, exit_price REAL, quantity REAL,
            pnl REAL, entry_timestamp TEXT, strategy TEXT)"""
        )
        db.execute(
            "INSERT INTO trade_logs VALUES (?, 'YES', 0.4, 0.65, 5, ?, '2026-04-06', ?)",
            (ticker, pnl, "local"),
        )
        db.commit()


@pytest.fixture
def home(tmp_path, monkeypatch):
    # An installed package, a program's launch directory and an account runtime
    # can all be different. A file near package code belongs to a different user.
    install = tmp_path / "install"
    install.mkdir()
    create(install / NAME, "OTHER-PACKAGE")
    monkeypatch.setattr(cli, "__file__", str(install / "kalshi_toolbox" / "cli.py"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(install))
    return tmp_path / NAME


def run(*args):
    options = cli.build_parser().parse_args(["history", *args])
    options.func(options)


def test_working_directory_wins_even_when_an_install_ledger_exists(home, capsys):
    create(home, "LOCAL")
    run()
    out = capsys.readouterr().out
    assert "LOCAL" in out and "OTHER-PACKAGE" not in out
    assert "Local" in out and "account" in out


def test_no_fallback_or_creation(home, capsys):
    run()
    assert "No trading database found" in capsys.readouterr().out
    assert not home.exists()


def test_explicit_path_handles_uri_characters_and_status_is_redacted(home, capsys):
    path = home.with_name("SECRET # ?%2f.db")
    create(path)
    run("--database", str(path), "--check")
    out = capsys.readouterr()
    assert "Local trade rows readable" in out.out and not out.err
    assert not any(t in out.out for t in ("SECRET", BAD, "$", "1.25", "OTHER-PACKAGE", "2026"))
    assert not home.exists()
    run("--database", str(path))
    assert BAD in capsys.readouterr().out


@pytest.mark.parametrize(
    "problem", ["symlink", "hardlink", "-journal", "-wal", "-shm", "orphan", "directory"]
)
def test_suspicious_sources_fail_before_any_identifying_output(home, problem, capsys):
    if problem in ("symlink", "hardlink"):
        target = home.with_name("other.db")
        create(target)
        if problem == "symlink":
            home.symlink_to(target)
        else:
            os.link(target, home)
    elif problem == "directory":
        home.mkdir()
    elif problem == "orphan":
        Path(str(home) + "-journal").write_bytes(b"pending")
    else:
        create(home)
        Path(str(home) + problem).touch()
    before = set(home.parent.iterdir())
    with pytest.raises(SystemExit) as err:
        run()
    assert err.value.code == 1
    out = capsys.readouterr()
    assert "Error fetching history" in out.out
    assert BAD not in out.out and "OTHER-PACKAGE" not in out.out and not out.err
    assert set(home.parent.iterdir()) == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("pnl", None),
        ("pnl", "SECRET"),
        ("pnl", float("inf")),
        ("quantity", -3),
        ("entry_price", 5),
        ("exit_price", None),
        ("market_id", "MARKET\x1b"),
        ("strategy", "SECRET\n"),
        ("entry_timestamp", "no-date"),
        ("side", "maybe"),
    ],
)
def test_a_bad_older_row_suppresses_all_results_even_with_limit_one(home, field, value, capsys):
    create(home)
    with closing(sqlite3.connect(home)) as db:
        db.execute("UPDATE trade_logs SET " + field + "=?", (value,))
        db.execute("INSERT INTO trade_logs VALUES (?, 'NO', .3,.7,2,.8,'2026-05-01','ok')", (BAD,))
        db.commit()
    with pytest.raises(SystemExit) as err:
        run("--limit", "1")
    assert err.value.code == 1
    out = capsys.readouterr()
    assert "Error fetching history" in out.out and not out.err
    assert all(s not in out.out for s in [BAD, "Total Trades", "SECRET", "$", "OTHER-PACKAGE"])


def test_active_wal_holds_then_clean_wal_preserves_directory(home, capsys):
    create(home)
    backup = home.with_name("consistent.db")
    with closing(sqlite3.connect(home)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("UPDATE trade_logs SET pnl=-1")
        db.commit()
        with pytest.raises(SystemExit):
            run()
        assert BAD not in capsys.readouterr().out
        with closing(sqlite3.connect(backup)) as copy:
            db.backup(copy)
    before = {p: p.read_bytes() for p in home.parent.glob("*.db*")}
    # Closing the last writer does not guarantee SQLite removes the sidecars.
    if any(p.name.startswith(NAME + "-") for p in before):
        with pytest.raises(SystemExit):
            run("--check")
        assert BAD not in capsys.readouterr().out
    else:
        run("--check")
        assert "readable" in capsys.readouterr().out
    run("--database", str(backup), "--check")
    assert "readable" in capsys.readouterr().out
    assert before == {p: p.read_bytes() for p in home.parent.glob("*.db*")}


@pytest.mark.parametrize("value", ["0", "-1", "501"])
def test_limit_cannot_request_all_trades(home, value, capsys):
    create(home)
    with pytest.raises(SystemExit) as err:
        run("--limit", value)
    assert err.value.code == 1 and BAD not in capsys.readouterr().out


def test_stable_status_for_empty_or_missing(home, capsys):
    run("--check")
    assert "No trading database" in capsys.readouterr().out
    with closing(sqlite3.connect(home)) as db:
        db.execute("create table unrelated (a text)")
    run("--check")
    assert "No trade history yet" in capsys.readouterr().out


def test_sort_recent_by_instant_and_label_local_only(home, capsys):
    create(home)
    with closing(sqlite3.connect(home)) as db:
        db.execute("UPDATE trade_logs SET entry_timestamp='2026-04-06T10:00:00+03:00'")
        db.execute(
            "INSERT INTO trade_logs VALUES ('NEW', 'NO', .3,.7,2,.8,'2026-04-06T08:00:00Z','ok')"
        )
        db.commit()
    run("--limit", "1")
    out = capsys.readouterr().out
    assert "NEW" in out and BAD not in out and "Total Trades:  2" in out


async def test_mcp_same_snapshot_and_no_unlimited_or_broken_read(home, monkeypatch):
    pytest.importorskip("mcp")
    from kalshi_toolbox import mcp_server as mcp

    monkeypatch.setattr(
        mcp, "__file__", str(home.parent / "install" / "kalshi_toolbox" / "mcp_server.py")
    )
    missing = await mcp.history()
    assert "error" in missing and "OTHER-PACKAGE" not in str(missing)
    create(home)
    for n in (0, False, -1, 501):
        assert "error" in await mcp.history(n)
    result = await mcp.history(1)
    assert result["total_trades"] == 1 and result["scope"] == "local_trade_logs"
    assert result["recent"][0]["market_id"] == BAD
    with closing(sqlite3.connect(home)) as db:
        db.execute("UPDATE trade_logs SET pnl=NULL")
        db.commit()
    broken = await mcp.history(1)
    assert "error" in broken and BAD not in str(broken) and "total_pnl" not in broken


@pytest.mark.parametrize("change", ["replace", "journal", "gone", "edit", "link"])
def test_concurrent_changes_never_escape_as_a_readable_snapshot(home, monkeypatch, capsys, change):
    from kalshi_toolbox.agent import history

    create(home)
    original = history._collect

    def read_then_change(db, limit):
        report = original(db, limit)
        other = home.with_name("other.db")
        if change == "replace":
            other.write_bytes(home.read_bytes())
            os.replace(other, home)
        elif change == "journal":
            Path(str(home) + "-journal").touch()
        elif change == "gone":
            home.rename(other)
        elif change == "link":
            os.link(home, other)
        else:
            with closing(sqlite3.connect(home)) as writer:
                writer.execute("UPDATE trade_logs SET pnl=-2.0")
                writer.commit()
        return report

    monkeypatch.setattr(history, "_collect", read_then_change)
    with pytest.raises(SystemExit) as failure:
        run()
    assert failure.value.code == 1
    out = capsys.readouterr().out
    assert "Error fetching history" in out and BAD not in out and "$" not in out


def test_snapshot_is_query_only(home):
    from kalshi_toolbox.utils.sqlite_snapshot import read_snapshot

    create(home)
    before = home.read_bytes()
    with pytest.raises(sqlite3.OperationalError):
        read_snapshot(home, lambda db: db.execute("UPDATE trade_logs SET pnl=0"))
    assert before == home.read_bytes()


def test_view_cannot_pose_as_stored_trade_rows(home, capsys):
    with closing(sqlite3.connect(home)) as db:
        db.execute("CREATE VIEW trade_logs AS SELECT 1 as val")
    with pytest.raises(SystemExit):
        run()
    assert "Error fetching history" in capsys.readouterr().out
