"""Only temporary fictional records. Exercise SQLite with competing writers."""
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from kalshi_toolbox.paper import tracker


@pytest.fixture()
def db(tmp_path, monkeypatch):
    path = tmp_path / "demo" / "paper.db"
    monkeypatch.setattr(tracker, "DB_PATH", str(path))
    return path


def signal():
    return tracker.log_signal("EXAMPLE", "Fixture", "NO", 0.42, 0.77, "local", once_per_market=True)


def test_scan_is_idempotent_under_competing_writers(db):
    tracker.get_connection().close()
    ready = Barrier(2)

    def attempt(_):
        ready.wait(timeout=3)
        return signal()

    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = list(pool.map(attempt, range(2)))
    assert ids.count(None) == 1
    (row,) = tracker.get_pending_signals()
    assert row["id"] in ids
    assert tracker.has_signal("EXAMPLE")
    tracker.settle_signal(row["id"], 1)
    assert signal() is None
    assert len(tracker.get_all_signals()) == 1
    assert not tracker.has_signal("OTHER")


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_new_paper_dbs_are_private_even_with_permissive_umask(db):
    old = os.umask(0o022)
    try:
        tracker.get_connection().close()
        analysis = tracker.analysis_path()
    finally:
        os.umask(old)
    assert db.parent.stat().st_mode & 0o077 == 0
    assert db.stat().st_mode & 0o077 == 0
    assert os.stat(analysis).st_mode & 0o077 == 0
    assert analysis != str(db)
    assert os.path.dirname(analysis) == str(db.parent)
    assert tracker.analysis_path() == analysis


@pytest.mark.parametrize("which", ["analysis", "signals"])
@pytest.mark.parametrize("kind", ["existing", "symlink", "hardlink"])
def test_refuse_unrelated_or_linked_database(tmp_path, db, which, kind):
    db.parent.mkdir()
    dest = db if which == "signals" else db.with_name(db.name + ".analysis.db")
    original = dest if kind == "existing" else tmp_path / "existing.db"
    with sqlite3.connect(original) as conn:
        conn.execute("CREATE TABLE positions (id INTEGER PRIMARY KEY)")
    before = original.read_bytes()
    if kind == "symlink":
        dest.symlink_to(original)
    elif kind == "hardlink":
        os.link(original, dest)
    with pytest.raises((OSError, ValueError)):
        tracker.analysis_path() if which == "analysis" else tracker.get_connection()
    assert original.read_bytes() == before


def test_other_table_named_signals_does_not_acquire_paper_indexes(db):
    db.parent.mkdir()
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE signals(market_id TEXT, outcome TEXT)")
    before = db.read_bytes()
    with pytest.raises(ValueError):
        tracker.get_connection()
    assert db.read_bytes() == before


def test_legacy_paper_schema_keeps_historical_repeats(db):
    db.parent.mkdir()
    with sqlite3.connect(db) as conn:
        tracker._ensure_db(conn)
    for _ in range(2):
        tracker.log_signal("EXAMPLE", "Fixture", "NO", 0.42, 0.77, "local")
    assert signal() is None
    assert len(tracker.get_all_signals()) == 2


def test_fresh_package_does_not_need_a_writable_install_directory(tmp_path, monkeypatch):
    prefix = tmp_path / "site-packages"
    monkeypatch.setattr(tracker, "__file__", str(prefix / "kalshi_toolbox" / "paper" / "tracker.py"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("PAPER_TRADING_DB", raising=False)
    assert tracker.default_path() == str(tmp_path / ".local" / "share" / "kalshi-toolbox" / "paper_trades.db")
    legacy = prefix / "data" / "paper_trades.db"
    legacy.parent.mkdir(parents=True)
    legacy.touch()
    assert tracker.default_path() == str(legacy)
    monkeypatch.setenv("PAPER_TRADING_DB", "~/explicit.db")
    assert tracker.default_path() == str(tmp_path / "explicit.db")
