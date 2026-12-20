"""Local receipt evidence must survive numeric conversion and overlapping writes."""

import math
from decimal import localcontext

import pytest

from kalshi_toolbox.agent.attribution import load_rows
from kalshi_toolbox.agent.journal import load_journal, write_journal
from kalshi_toolbox.agent.submissions import read_submission_rows
from kalshi_toolbox.utils import records
from kalshi_toolbox.utils.records import RecordError, read_records, replace_records

VALID = b'{"count":2.75,"flag":true}\n'
LOSSY = b'{"count":2.75000000000000001,"flag":true}\n'


def sample(tmp_path, payload=VALID):
    path = tmp_path / "example.jsonl"
    path.write_bytes(payload)
    path.chmod(0o600)
    return path


@pytest.mark.parametrize(
    "line",
    [
        LOSSY,
        b'{"est_prob":1.00000000000000001}\n',
        b'{"outcome":{"pnl":-1e-9999}}\n',
        b'{"price":0.41999999999999999999999}\n',
        b'{"fee":9007199254740993.0}\n',
    ],
)
@pytest.mark.parametrize(
    "read",
    [
        read_records,
        read_submission_rows,
        lambda p: load_rows(str(p)),
        lambda p: load_journal(str(p), strict=True),
    ],
)
def test_rounding_is_never_evidence_of_an_exact_match(tmp_path, line, read):
    path = sample(tmp_path, VALID + line)
    with localcontext() as ctx:
        ctx.prec = 2
        with pytest.raises(RecordError, match="line 2") as error:
            read(path)
    assert str(tmp_path) not in str(error.value)
    assert line.decode().strip() not in str(error.value)
    assert path.read_bytes() == VALID + line


def test_an_edit_hidden_by_float_rounding_cannot_be_written_away(tmp_path):
    path = sample(tmp_path)
    snapshot = load_journal(str(path), strict=True)
    path.write_bytes(LOSSY)
    with pytest.raises(RecordError):
        write_journal([{"count": 3}], str(path), expected=snapshot)
    assert path.read_bytes() == LOSSY


def test_round_trip_valid_values_include_long_floats_and_integers(tmp_path):
    path = tmp_path / "normal.jsonl"
    rows = [
        dict(
            price=math.nextafter(0.5, 0.0),
            count=1.25,
            p=1e-14,
            small=5e-324,
            big=10**130,
            other=2 / 3,
        )
    ]
    write_journal(rows, str(path))
    assert read_records(path) == load_journal(str(path), strict=True) == rows
    assert read_records(sample(tmp_path, b'{"count":2.750000000,"value":125e-3}\n')) == [
        {"count": 2.75, "value": 0.125}
    ]


def changed(path, mode):
    if mode == "append":
        with path.open("ab") as out:
            out.write(b'{"count":4}\n')
    elif mode == "replace":
        new = path.with_suffix(".new")
        new.write_bytes(VALID)
        new.replace(path)
    elif mode == "rewrite":
        path.write_bytes(b'{"count":90}\n')
    elif mode == "remove":
        path.unlink()
    else:
        raise AssertionError("invalid test")


@pytest.mark.parametrize("mode", ["append", "replace", "rewrite", "remove"])
def test_racing_reader_cannot_return_a_snapshot_of_the_wrong_version(tmp_path, monkeypatch, mode):
    path = sample(tmp_path)
    decode = records.loads
    once = []

    def updating(*args, **kwargs):
        if not once:
            changed(path, mode)
            once.append(True)
        return decode(*args, **kwargs)

    monkeypatch.setattr(records, "loads", updating)
    with pytest.raises(RecordError, match="changed"):
        read_records(path)
    assert once


@pytest.mark.parametrize("mode", ["append", "replace", "rewrite", "remove"])
@pytest.mark.parametrize("kind", ["journal", "single"])
def test_writer_rechecks_the_source_after_syncing_the_temporary_file(
    tmp_path, monkeypatch, mode, kind
):
    path = sample(tmp_path)
    expected = read_records(path)
    synced = records.os.fsync
    competing = []

    def sync_then_change(fd):
        synced(fd)
        if not competing:
            changed(path, mode)
            competing.append(path.read_bytes() if path.exists() else None)

    monkeypatch.setattr(records.os, "fsync", sync_then_change)
    with pytest.raises(RecordError, match="changed"):
        if kind == "journal":
            replace_records(path, [dict(count=100)], expected=expected)
        else:
            with records.writer_lock(path):
                records.replace_bytes_locked(path, b"{}")
    assert (path.read_bytes() if path.exists() else None) == competing[0]
    assert set(tmp_path.iterdir()).issubset({path, path.with_name(path.name + ".lock")})


def test_concurrent_first_write_is_not_replaced(tmp_path, monkeypatch):
    path = tmp_path / "first.jsonl"
    sync = records.os.fsync

    def capture(fd):
        sync(fd)
        if not path.exists():
            path.write_bytes(VALID)

    monkeypatch.setattr(records.os, "fsync", capture)
    with pytest.raises(RecordError, match="changed"):
        replace_records(path, [dict(count=7)], expected=[])
    assert path.read_bytes() == VALID


def test_explicit_recovery_remains_separate_from_strict_evidence(tmp_path):
    path = sample(tmp_path, VALID + LOSSY + b"not json\n")
    assert load_journal(str(path), strict=False) == [{"count": 2.75, "flag": True}]
    with pytest.raises(RecordError, match="line 2"):
        load_journal(str(path), strict=True)


@pytest.mark.parametrize("mode", ["replace", "remove"])
def test_read_cannot_turn_a_disappearing_file_into_first_run(tmp_path, monkeypatch, mode):
    path = sample(tmp_path)
    original = records.open_record

    def race(target):
        changed(target, mode)
        return original(target)

    monkeypatch.setattr(records, "open_record", race)
    with pytest.raises(RecordError, match="changed"):
        read_records(path)


def test_a_genuinely_missing_journal_is_still_empty(tmp_path):
    path = tmp_path / "absent"
    assert read_records(path) == []
    assert not path.exists()


@pytest.mark.parametrize("mode", ["append", "replace", "rewrite", "remove"])
def test_bounded_copies_use_the_same_snapshot_checks(tmp_path, mode):
    path = sample(tmp_path)
    with pytest.raises(RecordError, match="changed"):
        with records.stable_copy(path, 4096) as payload:
            assert payload == VALID
            changed(path, mode)


def test_bounded_copy_distinguishes_a_missing_original_from_a_mid_read_loss(tmp_path, monkeypatch):
    path = tmp_path / "initial"
    with pytest.raises(FileNotFoundError):
        with records.stable_copy(path, 4096):
            pytest.fail("missing copy")
    path.write_bytes(VALID)
    original = records.open_record

    def race(target):
        target.unlink()
        return original(target)

    monkeypatch.setattr(records, "open_record", race)
    with pytest.raises(RecordError, match="changed"):
        with records.stable_copy(path, 4096):
            pytest.fail("missing under reader")


def test_only_missing_at_entry_is_optional_for_a_stable_copy(tmp_path):
    path = tmp_path / "absent"
    with records.stable_copy(path, 512, missing_ok=True) as payload:
        assert payload is None
    with pytest.raises(FileNotFoundError):
        with records.stable_copy(path, 512):
            pytest.fail("no payload")
    path.write_bytes(b"")
    with records.stable_copy(path, 512, missing_ok=True) as payload:
        assert payload == b""
    path.unlink()
    path.symlink_to("missing")
    with pytest.raises(RecordError):
        with records.stable_copy(path, 512, missing_ok=True):
            pytest.fail("broken link")


@pytest.mark.parametrize("value", [False, None, 1, "yes", object()])
def test_replace_needs_explicit_confirmation(tmp_path, value):
    path = sample(tmp_path)
    with records.writer_lock(path), pytest.raises(RecordError):
        records.replace_bytes_locked(path, b"{}", unchanged=lambda: value)
    assert path.read_bytes() == VALID
    assert {p.name for p in tmp_path.iterdir()} == {path.name, path.name + ".lock"}
