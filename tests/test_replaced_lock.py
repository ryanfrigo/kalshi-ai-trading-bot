"""A writer waiting on an old inode must never enter the replacement writer's section."""

from concurrent.futures import ThreadPoolExecutor
import os
from threading import Event

import pytest

from kalshi_toolbox.utils import records

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Requires POSIX open-file rename")


def interfere(lock, change):
    old = lock.with_suffix(".prior")
    if change == "extra link":
        old.hardlink_to(lock)
    else:
        lock.rename(old)
        if change == "new file":
            lock.touch(mode=0o600)
        elif change == "redirect":
            lock.symlink_to(old)
        else:
            assert change == "missing"


CHANGES = ["new file", "missing", "extra link", "redirect"]


@pytest.mark.parametrize("change", CHANGES)
def test_a_waiter_on_an_old_file_never_starts_a_write(tmp_path, monkeypatch, change):
    import fcntl

    path = tmp_path / "example"
    lock = tmp_path / "example.lock"
    waiting = Event()
    entered = []
    acquire = fcntl.flock

    def observed(fd, flag):
        waiting.set()
        return acquire(fd, flag)

    def writer():
        with records.writer_lock(path):
            entered.append(True)
            records.append_locked(path, [{"sample": 1}])

    with ThreadPoolExecutor(max_workers=1) as pool:
        with lock.open("xb") as first:
            acquire(first.fileno(), fcntl.LOCK_EX)
            monkeypatch.setattr(fcntl, "flock", observed)
            task = pool.submit(writer)
            assert waiting.wait(timeout=5)
            interfere(lock, change)
        with pytest.raises(records.RecordError):
            task.result(timeout=5)
    assert not entered and not path.exists()


@pytest.mark.parametrize("change", CHANGES)
def test_an_inflight_lock_change_cannot_report_success(tmp_path, change):
    path = tmp_path / "example"
    lock = tmp_path / "example.lock"
    with pytest.raises(records.RecordError):
        with records.writer_lock(path):
            interfere(lock, change)
    assert not path.exists()


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("single", [False, True])
def test_lock_replacement_before_rename_preserves_the_source(tmp_path, monkeypatch, change, single):
    path = tmp_path / "example"
    lock = tmp_path / "example.lock"
    previous = b'{"prior":1}\n'
    path.write_bytes(previous)
    synced = []
    original = os.fsync

    def displaced(fd):
        original(fd)
        if not synced:
            interfere(lock, change)
            synced.append(True)

    monkeypatch.setattr(os, "fsync", displaced)
    with pytest.raises(records.RecordError):
        if single:
            with records.writer_lock(path):
                records.replace_bytes_locked(path, b'{"new":2}')
        else:
            records.replace_records(path, [{"new": 2}], expected=[{"prior": 1}])
    assert synced and path.read_bytes() == previous
    assert {x.name for x in tmp_path.iterdir()} <= {"example", "example.lock", "example.prior"}


def test_the_original_error_survives_a_displaced_lock(tmp_path):
    with pytest.raises(RuntimeError, match="interrupted"):
        with records.writer_lock(tmp_path / "example"):
            interfere(tmp_path / "example.lock", "new file")
            raise RuntimeError("interrupted")


@pytest.mark.parametrize("operation", ["append", "sibling", "replace", "inner"])
def test_early_displacement_prevents_any_write_and_does_not_poison_later_work(tmp_path, operation):
    path = tmp_path / "example"
    lock = tmp_path / "example.lock"
    sibling = tmp_path / "index"
    with pytest.raises(records.RecordError):
        with records.writer_lock(path):
            interfere(lock, "new file")
            if operation == "inner":
                with records.writer_lock(sibling):
                    records.append_locked(sibling, [{"sample": 1}])
            elif operation == "replace":
                records.replace_bytes_locked(path, b"new")
            else:
                records.append_locked(sibling if operation == "sibling" else path, [{"sample": 1}])
    assert not path.exists() and not sibling.exists()
    with records.writer_lock(path):
        records.append_locked(path, [{"sample": 2}])
    assert records.read_records(path) == [{"sample": 2}]


@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize("after", ["journal", "index"])
async def test_a_displaced_reservation_never_reaches_the_client(
    tmp_path, monkeypatch, action, after
):
    from kalshi_toolbox.agent import submissions
    from kalshi_toolbox.agent.request_index import index_path
    from tests.test_agent_toolbelt import _FillClient, _submit

    path = tmp_path / "j.jsonl"
    index = index_path(path)
    intercepted = []

    def moved(p, rows):
        records.append_locked(p, rows)
        if p == (path if after == "journal" else index):
            interfere(tmp_path / "j.jsonl.lock", "new file")
            intercepted.append(p)

    monkeypatch.setattr(submissions, "append_locked", moved)
    fake = _FillClient({"order_id": "unexpected"})
    denied = await _submit(action, fake, tmp_path)
    assert not denied["ok"] and not fake.placed and len(intercepted) == 1
    assert index.exists() is (after == "index")
    assert records.read_records(path)[0]["status"] == "pending"
    before = path.read_bytes()
    for route in ("buy", "sell"):
        blocked = await _submit(route, fake, tmp_path)
        assert not blocked["ok"] and not fake.placed
        assert path.read_bytes() == before
    assert len(intercepted) == 1
