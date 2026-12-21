"""Atomic, owner-only files for local accounting and risk evidence."""

import os
import stat
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path


class RecordError(ValueError):
    """The stored records need attention before the next update."""


_CURRENT = object()


def directory_identity(directory: Path) -> tuple[int, int] | None:
    """Distinguish a first use from a replaced folder or a dangling link."""
    try:
        info = directory.stat()
    except FileNotFoundError:
        if directory.is_symlink():
            raise
        return None
    return info.st_dev, info.st_ino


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


def open_record(path: Path):
    """Open regular, single-link local records for reading without following links."""
    return _open(path, os.O_RDONLY, "rb")


def append_record_line(path: Path, data: bytes, *, expected=_CURRENT) -> None:
    """Append a complete line to a private local file without rewriting its history."""
    if not data or b"\n" in data or b"\r" in data:
        raise RecordError("Expected one record")
    line = data + b"\n"
    with writer_lock(path):
        before = record_version(path)
        if expected is not _CURRENT and before != expected:
            raise RecordError("Record file changed before append.")
        flags = os.O_RDWR | os.O_APPEND
        if before is None:
            flags |= os.O_CREAT | os.O_EXCL
        with _open(path, flags, "a+b") as stream:
            info = os.fstat(stream.fileno())
            if before is not None and _version(info) != before:
                raise RecordError("Record file changed while opening.")
            if os.name == "posix" and info.st_mode & 0o077:
                raise RecordError("Check permissions before appending private records.")
            if info.st_size:
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    raise RecordError("Incomplete last line. Preserve the file for review.")
            _check_locks()
            if record_version(path) != _version(info):
                raise RecordError("Records changed before append.")
            stream.seek(0, os.SEEK_END)
            if stream.write(line) != len(line):
                raise RecordError("Incomplete write. Verify the last record.")
            stream.flush()
            os.fsync(stream.fileno())
            after = os.fstat(stream.fileno())
            if after.st_size != info.st_size + len(line) or record_version(path) != _version(after):
                raise RecordError("Records changed while appending. Verify the last record.")
        sync_directory(path.parent)


def write_stop_marker(path: Path, data: bytes) -> None:
    """Create the marker before writing its reason. Even an empty marker stops orders."""
    # O_TRUNC would truncate an unsafe target before checking the opened descriptor.
    with _open(path, os.O_WRONLY | os.O_CREAT, "wb") as marker:
        marker.truncate(0)
        marker.write(data)
        marker.flush()
        os.fsync(marker.fileno())
    sync_directory(path.parent)


def _version(info: os.stat_result) -> tuple:
    return (
        info.st_dev,
        info.st_ino,
        info.st_nlink,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def record_version(path: Path) -> tuple | None:
    """Distinguish a missing file from a replacement with identical contents."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    _check_file(info)
    return _version(info)


# Verify the lock still points to the same file before installing an update.
_held: ContextVar[tuple[tuple[Path, tuple], ...]] = ContextVar("record_locks", default=())


def _check_locks() -> None:
    for lock, version in _held.get():
        if record_version(lock) != version:
            raise RecordError("Writer lock changed. Preserve the files and check for prior writes.")


@contextmanager
def writer_lock(path: Path, *, wait: bool = True):
    """Lock a stable sibling. Yield whether this call created the lock file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    try:
        opened = _open(lock, os.O_CREAT | os.O_EXCL | os.O_RDWR, "r+b")
        created = True
    except FileExistsError:
        opened = _open(lock, os.O_RDWR, "r+b")
        created = False
    with opened as stream:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            flags = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(stream.fileno(), flags)
        # A restore can rename the lock file while this process is waiting.
        # Compare the locked descriptor with the path other writers open.
        held = (lock.absolute(), _version(os.fstat(stream.fileno())))
        token = _held.set((*_held.get(), held))
        try:
            _check_locks()
            _check_target(path)
            yield created
            _check_locks()
        finally:
            _held.reset(token)  # Closing the descriptor also releases the OS lock.


def _install(path: Path, tmp: Path, before: tuple | None) -> None:
    # A writer outside the lock may have edited the original while the
    # replacement was being serialized. This check cannot replace the lock.
    if record_version(path) != before:
        raise RecordError("Usage changed during an update. Check billing before resuming.")
    _check_locks()
    tmp.replace(path)
    sync_directory(path.parent)


def replace_bytes_locked(path: Path, data: bytes, *, expected=_CURRENT) -> None:
    """Install a private record under writer_lock, checking for concurrent edits."""
    before = record_version(path) if expected is _CURRENT else expected
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
            out.close()
            _install(path, tmp, before)
        finally:
            out.close()
            tmp.unlink(missing_ok=True)
