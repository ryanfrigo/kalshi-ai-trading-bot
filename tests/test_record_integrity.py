"""Private ledgers survive interrupted reads and concurrent local writers."""

import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from kalshi_toolbox.agent.journal import append_decision, load_journal, write_journal
from kalshi_toolbox.agent.report import _settlements_section
from kalshi_toolbox.agent.settle import load_settlements, record_settlements, summarize_settlements
from kalshi_toolbox.utils.records import RecordError


@pytest.mark.parametrize("bad", [
    b'{"partial":', b"[]", b"null", b'{"bad":NaN}', b"\x80",
    b'{"nested":{"id":1,"id":2}}', b'{"bad":1e400}',
])
def test_recovered_subset_cannot_replace_a_corrupt_original(tmp_path, bad):
    path = tmp_path / "j.jsonl"
    original = b'{"a":1}\n' + bad + b'\n{"b":2}\n'
    path.write_bytes(original)
    subset = load_journal(str(path))
    assert subset == [{"a": 1}, {"b": 2}]
    with pytest.raises(RecordError, match="line 2"):
        write_journal([], str(path), expected=subset)
    with pytest.raises(RecordError, match="line 2"):
        record_settlements([{"ticker": "test"}], str(path))
    assert path.read_bytes() == original


def test_no_newline_and_failed_serialization_leave_prior_data_intact(tmp_path):
    path = tmp_path / "j.jsonl"
    path.write_text('{"n": 1}')
    append_decision({"n": 2}, str(path))
    both = load_journal(str(path), strict=True)
    assert both == [{"n": 1}, {"n": 2}]
    with pytest.raises(ValueError):
        write_journal([*both, {"n": float("nan")}], str(path), expected=both)
    assert load_journal(str(path), strict=True) == both
    assert sorted(p.name for p in tmp_path.iterdir()) == ["j.jsonl", "j.jsonl.lock"]


def test_parallel_writers_and_same_length_stale_snapshot(tmp_path):
    path = str(tmp_path / "j.jsonl")
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda n: append_decision({"n": n}, path), range(40)))
    rows = load_journal(path, strict=True)
    assert sorted(r["n"] for r in rows) == list(range(40))
    edited = [{"changed": True}, *rows[1:]]
    write_journal(edited, path, expected=rows)
    with pytest.raises(RecordError, match="Records changed"):
        write_journal(rows, path, expected=rows)
    assert load_journal(path, strict=True) == edited
    if os.name == "posix":
        assert os.stat(path).st_mode & 0o077 == 0


def test_concurrent_settlements_and_scalar_reporting(tmp_path):
    path = str(tmp_path / "s.jsonl")
    row = {"ticker": "test", "held_side": "no", "result": "scalar", "won": False, "pnl": 0.01,
           "count": 1, "cost": 0.50, "fee": 0.01, "revenue": 0.52}
    with ThreadPoolExecutor(max_workers=5) as pool:
        saved = list(pool.map(lambda _: record_settlements([row], path), range(12)))
    assert sum(len(batch) for batch in saved) == 1
    assert load_settlements(path) == [row]
    summary = summarize_settlements([row])
    assert summary["win_rate"] is None
    text = "\n".join(_settlements_section(summary))
    assert "archived history" in text and "| NO | 1 | 0 | n/a |" in text


def test_record_file_link_cannot_change_the_target(tmp_path):
    path, target = tmp_path / "j.jsonl", tmp_path / "target"
    target.write_text("preserve")
    path.symlink_to(target)
    with pytest.raises(RecordError):
        append_decision({}, str(path))
    with pytest.raises(RecordError):
        write_journal([], str(path))
    assert target.read_text() == "preserve"


@pytest.mark.parametrize("suffix", ["", ".lock"])
def test_record_and_lock_must_not_be_hard_links(tmp_path, suffix):
    path, target = tmp_path / "j.jsonl", tmp_path / "target"
    target.write_text("{}\n")
    os.link(target, tmp_path / ("j.jsonl" + suffix))
    if not suffix:
        with pytest.raises(RecordError):
            load_journal(str(path), strict=True)
    with pytest.raises(RecordError):
        append_decision({}, str(path))
    with pytest.raises(RecordError):
        write_journal([], str(path))
    assert target.read_text() == "{}\n"


def test_record_replacement_detects_changed_scalar_type(tmp_path):
    path = str(tmp_path / "j.jsonl")
    append_decision({"count": True}, path)
    with pytest.raises(RecordError, match="Records changed"):
        write_journal([], path, expected=[{"count": 1}])
    assert load_journal(path)[0]["count"] is True


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory durability")
def test_record_append_and_rename_sync_parent_after_file(tmp_path, monkeypatch):
    import stat

    path = str(tmp_path / "j.jsonl")
    calls = []
    real = os.fsync

    def track(fd):
        calls.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        real(fd)

    monkeypatch.setattr(os, "fsync", track)
    append_decision({"count": 1}, path)
    assert calls[-2:] == ["file", "dir"]
    write_journal([], path, expected=[{"count": 1}])
    assert calls[-2:] == ["file", "dir"]


def test_non_file_does_not_get_replaced(tmp_path):
    path = tmp_path / "folder"
    path.mkdir()
    with pytest.raises(RecordError):
        write_journal([], str(path))
    assert path.is_dir()
