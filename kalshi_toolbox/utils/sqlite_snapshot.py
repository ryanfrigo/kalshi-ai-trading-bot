"""Read an inactive local SQLite file without creating a database or sidecars."""

from __future__ import annotations

import sqlite3
import stat
from contextlib import closing
from pathlib import Path
from typing import Callable, TypeVar

T = TypeVar("T")


def snapshot_version(path: Path) -> tuple | None:
    """Check for unfinished writes and distinguish a changed copy from absence."""
    for suffix in ("-wal", "-shm", "-journal"):
        try:
            Path(str(path) + suffix).lstat()
        except FileNotFoundError:
            continue
        raise ValueError("Active or interrupted database")
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Expected a regular database file with one link")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def read_snapshot(path: Path, read: Callable[[sqlite3.Connection], T]) -> T | None:
    """Return None for an absent file. Never emit partial results during the read.

    Use only with a quiescent file. SQLite's immutable mode deliberately skips
    locking and change detection. Reject sidecars and check identity around the
    whole callback, including its last query. The callback must materialize data.
    """
    path = path.absolute()
    before = snapshot_version(path)
    if before is None:
        return None
    uri = path.as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.1)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA temp_store=MEMORY")
        db.row_factory = sqlite3.Row
        data = read(db)
    if snapshot_version(path) != before:
        raise ValueError("Database changed during review")
    return data
