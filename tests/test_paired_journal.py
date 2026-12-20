"""Independent changes to either half of the journal invalidate a pending rewrite."""

from contextlib import contextmanager
import os

import pytest

from kalshi_toolbox.agent.journal import load_journal, write_journal
from kalshi_toolbox.agent.request_index import index_path
from kalshi_toolbox.agent.submissions import SubmissionJournal, read_submission_rows
from kalshi_toolbox.utils import records
from tests.test_request_terms import request
from tests.test_request_transitions import _state


def _reserve(tmp_path):
    path = tmp_path / "copy.jsonl"
    batch = SubmissionJournal.snapshot(str(path))
    row = request()
    batch.reserve(row)
    assert row["request_index"] == 1
    return path, batch, row


def _change(path, case):
    if case == "missing":
        path.rename(path.with_name("moved"))
    elif case == "appended":
        with path.open("ab") as out:
            out.write(b'{"v":1,"intent":"OTHER"}\n')
    elif case == "replaced":
        original = path.read_bytes()
        path.rename(path.with_name("prior"))
        with path.open("xb") as out:
            out.write(original)
        path.chmod(0o600)
    elif case == "permission":
        path.chmod(0o644)
    else:
        raise AssertionError


def _interrupt(monkeypatch, step, change):
    invoked = []

    def once():
        if not invoked:
            change()
            invoked.append(True)

    if step == "lock":
        lock = records.writer_lock

        @contextmanager
        def delayed(path):
            once()
            with lock(path):
                yield

        monkeypatch.setattr(records, "writer_lock", delayed)
    else:
        sync = os.fsync

        def changed(fd):
            sync(fd)
            once()

        monkeypatch.setattr(records.os, "fsync", changed)
    return invoked


@pytest.mark.parametrize("change", ["missing", "appended", "replaced", "permission"])
@pytest.mark.parametrize("step", ["lock", "sync"])
@pytest.mark.parametrize("operation", ["receipt", "ack", "rejection"])
def test_index_change_preserves_the_prior_request(tmp_path, monkeypatch, operation, step, change):
    if change == "permission" and os.name != "posix":
        pytest.skip("POSIX permissions")
    path, batch, pending = _reserve(tmp_path)
    sibling = index_path(path)
    original = path.read_bytes()
    invoked = _interrupt(monkeypatch, step, lambda: _change(sibling, change))
    with pytest.raises(records.RecordError):
        if operation == "receipt":
            write_journal([_state("buy", "1.25")], str(path), expected=[pending])
        else:
            batch.finish(pending, "order" if operation == "ack" else None)
    assert invoked and path.read_bytes() == original
    assert load_journal(str(path))[0]["status"] == "pending"
    with pytest.raises(records.RecordError):
        SubmissionJournal.snapshot(str(path))


@pytest.mark.parametrize("operation", ["receipt", "ack"])
def test_permission_change_before_the_lock_is_detected(tmp_path, monkeypatch, operation):
    if os.name != "posix":
        pytest.skip("POSIX permissions")
    path, batch, pending = _reserve(tmp_path)
    original = path.read_bytes()
    invoked = _interrupt(monkeypatch, "lock", lambda: _change(path, "permission"))
    with pytest.raises(records.RecordError):
        if operation == "ack":
            batch.finish(pending, "order")
        else:
            write_journal([_state("buy", "1.25")], str(path), expected=[pending])
    assert invoked and path.read_bytes() == original and path.stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize("mode", ["read", "submission"])
def test_journal_replaced_during_index_read_cannot_look_verified(tmp_path, monkeypatch, mode):
    path, _, _ = _reserve(tmp_path)
    opened = []
    original = records.open_record

    def racing(file):
        if file == index_path(path) and not opened:
            _change(path, "replaced")
            opened.append(file)
        return original(file)

    monkeypatch.setattr(records, "open_record", racing)
    with pytest.raises(records.RecordError):
        if mode == "submission":
            read_submission_rows(path)
        else:
            load_journal(str(path), strict=True)
    assert opened


def test_unexpected_first_index_does_not_allow_a_legacy_rewrite(tmp_path, monkeypatch):
    path = tmp_path / "legacy.jsonl"
    write_journal([{"ticker": "CASE"}], str(path))
    before = path.read_bytes()
    invoked = _interrupt(monkeypatch, "sync", lambda: _change(index_path(path), "appended"))
    with pytest.raises(records.RecordError):
        write_journal([{"ticker": "ANOTHER"}], str(path))
    assert invoked and path.read_bytes() == before


@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize("step", ["lock", "sync"])
@pytest.mark.parametrize("change", ["missing", "appended", "replaced"])
async def test_an_acknowledgement_cannot_release_a_changed_pair(
    tmp_path, monkeypatch, action, step, change
):
    from tests.test_agent_toolbelt import _FillClient, _submit

    path = tmp_path / "j.jsonl"
    seen = []

    class Race(_FillClient):
        async def place_order(self, **kwargs):
            result = await super().place_order(**kwargs)
            seen.append(path.read_bytes())
            _interrupt(monkeypatch, step, lambda: _change(index_path(path), change))
            return result

    fake = Race({"order_id": "example-order"})
    result = await _submit(action, fake, tmp_path)
    assert len(fake.placed) == 1
    assert not result["ok"] and result["reason"] == "outcome_unknown"
    assert seen == [path.read_bytes()] and load_journal(str(path))[0]["status"] == "pending"
    for followup in ["buy", "sell"]:
        again = _FillClient({"order_id": "unexpected"})
        second = await _submit(followup, again, tmp_path)
        assert not second["ok"] and not again.placed
        assert seen == [path.read_bytes()]
