"""Local JSONL records with cooperating writers and atomic reconciliation."""

import json
import os
import stat
import tempfile
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from kalshi_toolbox.utils.strict_json import loads


class RecordError(ValueError):
    """The stored records need attention before the next update."""


def _check_file(info: os.stat_result) -> None:
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise RecordError("Expected a regular file without links. Verify the runtime directory.")


def _check_target(path: Path) -> None:
    try:
        _check_file(path.lstat())
    except FileNotFoundError:
        pass


def _open(path: Path, flags: int, mode: str):
    _check_target(path)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags, 0o600)
    try:
        _check_file(os.fstat(fd))
        return os.fdopen(fd, mode)
    except BaseException:
        os.close(fd)
        raise


def sync_directory(directory: Path) -> None:
    """Persist directory entries on POSIX after creating or replacing a file."""
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def same_records(left: list[dict], right: list[dict]) -> bool:
    """A boolean and a count of one must compare differently in a snapshot."""
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False
    )


def open_record(path: Path):
    """Open regular, single-link local records for reading without following links."""
    return _open(path, os.O_RDONLY, "rb")


def _version(info: os.stat_result) -> tuple:
    return (
        info.st_dev,
        info.st_ino,
        info.st_nlink,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def record_version(path: Path, *, require_content: bool = False) -> tuple | None:
    """Distinguish a missing file from a replacement with identical contents."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    _check_file(info)
    if require_content and not info.st_size:
        raise RecordError("Empty record file")
    return _version(info)


@contextmanager
def _record_stream(path: Path, *, strict: bool):
    """Only a file absent at the start of the read counts as missing."""
    before = record_version(path) if strict else None
    if strict and before is None:
        yield None
        return
    try:
        stream = open_record(path)
    except FileNotFoundError:
        if strict:
            raise RecordError("Records changed while opening. Rerun the review.") from None
        yield None
        return
    with stream:
        if strict and _version(os.fstat(stream.fileno())) != before:
            raise RecordError("Records changed while opening. Rerun the review.")
        yield stream
        if strict and (
            _version(os.fstat(stream.fileno())) != before or record_version(path) != before
        ):
            raise RecordError("Records changed while reading. Rerun the review.")


@contextmanager
def stable_copy(path: Path, limit: int, *, missing_ok: bool = False):
    """Check a bounded copy again after parsing and before releasing a result.

    Optional readers get None only for initial absence. A later file error
    must never be treated as an empty history or a missing restriction.
    """
    with _record_stream(path, strict=True) as stream:
        if stream is None:
            if missing_ok:
                yield None
                return
            raise FileNotFoundError
        info = os.fstat(stream.fileno())
        if info.st_size > limit:
            raise RecordError("Check a stable, bounded copy")
        payload = stream.read(limit + 1)
        if len(payload) != info.st_size:
            raise RecordError("Incomplete copy")
        yield payload


def read_records(path: Path, *, strict: bool = True, exact_numbers: bool = True) -> list[dict]:
    """Reject numbers that would change when loaded and check for concurrent edits.

    Use non-strict mode only for recovering the readable subset of a file.
    Rows with excessive precision are skipped during recovery by default.
    """
    records = []
    with _record_stream(path, strict=strict) as stream:
        if stream is None:
            return []
        for index, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = loads(line.decode("utf-8"), exact_numbers=exact_numbers)
                if not isinstance(row, dict):
                    raise ValueError
            except (ValueError, RecursionError):
                if strict:
                    raise RecordError(
                        f"Invalid record at line {index}. Preserve the original and reconcile a copy."
                    ) from None
            else:
                records.append(row)
    return records


# One lock may protect a journal and its index. Some reviews also hold
# multiple locks at once. Track each open lock in this execution context
# so the low-level write can check the same files the caller acquired.
_held: ContextVar[tuple[tuple[Path, tuple], ...]] = ContextVar("record_locks", default=())


def _check_locks() -> None:
    for lock, version in _held.get():
        if record_version(lock) != version:
            raise RecordError("Writer lock changed. Preserve the files and check for prior writes.")


@contextmanager
def writer_lock(path: Path):
    """Lock a stable sibling, since the data inode changes on replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    with _open(lock, os.O_CREAT | os.O_RDWR, "r+b") as stream:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        # A restore can rename the lock file while this process is waiting.
        # Compare the locked descriptor with the path other writers open.
        held = (lock.absolute(), _version(os.fstat(stream.fileno())))
        token = _held.set((*_held.get(), held))
        try:
            _check_locks()
            _check_target(path)
            yield
            _check_locks()
        finally:
            _held.reset(token)  # Closing the descriptor also releases the OS lock.


def append_locked(path: Path, rows: list[dict]) -> None:
    """Append under writer_lock. Never fuse a new decision to a partial last line."""
    block = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows).encode()
    _check_locks()
    with _open(path, os.O_CREAT | os.O_RDWR | os.O_APPEND, "a+b") as stream:
        if stream.seek(0, os.SEEK_END):
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                block = b"\n" + block
        _check_locks()
        stream.write(block)
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(path.parent)


def _install(path: Path, tmp: Path, before: tuple | None) -> None:
    # A writer outside the lock may have edited the original while the
    # replacement was being serialized. This check cannot replace the lock.
    if record_version(path) != before:
        raise RecordError("Records changed during reconciliation. Rerun the review.")
    _check_locks()
    tmp.replace(path)
    sync_directory(path.parent)


def replace_bytes_locked(
    path: Path, data: bytes, *, unchanged: Callable[[], bool] | None = None
) -> None:
    """Install one private record under writer_lock.

    Optionally confirm the caller's earlier read after taking our own version.
    _install checks that version again just before the rename.
    """
    before = record_version(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
            out.close()
            if unchanged is not None and unchanged() is not True:
                raise RecordError("Record changed before replacement.")
            _install(path, tmp, before)
        finally:
            out.close()
            tmp.unlink(missing_ok=True)


def replace_records(
    path: Path,
    rows: list[dict],
    *,
    expected: list[dict] | None,
    unchanged: Callable[[], bool] | None = None,
) -> None:
    """Abort if a new decision arrived during an API read or another writer won."""
    with writer_lock(path):
        before = record_version(path)
        if unchanged is not None and unchanged() is not True:
            raise RecordError("Records changed before reconciliation. Rerun the review.")
        if expected is not None and not same_records(read_records(path), expected):
            raise RecordError("Records changed during reconciliation. Rerun the review.")
        with tempfile.NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", delete=False
        ) as out:
            tmp = Path(out.name)
            try:
                for row in rows:
                    out.write(json.dumps(row, allow_nan=False) + "\n")
                out.flush()
                os.fsync(out.fileno())
                out.close()
                if unchanged is not None and unchanged() is not True:
                    raise RecordError("Records changed before replacement. Rerun the review.")
                _install(path, tmp, before)
            finally:
                tmp.unlink(missing_ok=True)
