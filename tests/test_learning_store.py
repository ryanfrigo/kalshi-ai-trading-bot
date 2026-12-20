"""Offline checks for the private append-only suggestions file."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from threading import Barrier

import pytest

from kalshi_toolbox.agent import learnings
from kalshi_toolbox.utils.records import RecordError

FIRST = {"kind": "sample", "claim": "first"}
NEXT = {"kind": "sample", "claim": "next"}
PRIVATE = "EXAMPLE-PRIVATE-VALUE"


@pytest.mark.parametrize(
    "bad",
    [
        '{"kind":"sample",',
        '{"kind":"sample","kind":"duplicate","claim":"next"}',
        '["not a record"]',
        "{}",
        "null",
        '{"kind":null,"claim":"other"}',
        '{"kind":"sample","claim":"   "}',
        '{"kind":"sample","claim":"other","x":NaN}',
        '{"kind":"sample","claim":"other","x":0.10000000000000001}',
        json.dumps(FIRST),
    ],
)
def test_invalid_prior_evidence_is_preserved_and_not_extended(tmp_path, bad):
    path = tmp_path / "review.jsonl"
    path.write_text(json.dumps(dict(FIRST, detail=PRIVATE)) + "\n" + bad)
    before = path.read_bytes()
    with pytest.raises(RecordError) as exc:
        learnings.append_learnings([NEXT], str(path))
    assert path.read_bytes() == before
    assert PRIVATE not in str(exc.value)
    with pytest.raises(RecordError):
        learnings.load_learnings(str(path), strict=True)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"kind": 0, "claim": "x"},
        {"kind": "sample", "claim": []},
        {"kind": " ", "claim": "x"},
        dict(FIRST, n=float("nan")),
        dict(NEXT, n=float("nan")),
        dict(NEXT, nested={1: "one"}),
        dict(NEXT, nested={1: "one", "1": "other"}),
    ],
)
def test_reject_the_whole_candidate_batch_before_appending(tmp_path, bad):
    path = tmp_path / "review.jsonl"
    with pytest.raises(RecordError):
        learnings.append_learnings([NEXT, bad], str(path))
    assert not path.exists()


def test_existing_file_without_trailing_newline_is_not_fused(tmp_path):
    path = tmp_path / "review.jsonl"
    original = json.dumps(FIRST).encode()
    path.write_bytes(original)
    assert learnings.append_learnings([NEXT, NEXT], str(path)) == [NEXT]
    assert path.read_bytes().startswith(original + b"\n")
    assert learnings.load_learnings(str(path), strict=True) == [FIRST, NEXT]
    before = path.read_bytes()
    assert not learnings.append_learnings([FIRST, NEXT], str(path))
    assert path.read_bytes() == before


@pytest.mark.parametrize("target", ["data", "lock"])
@pytest.mark.parametrize("link", ["symbolic", "hard"])
def test_never_write_through_linked_records_or_locks(tmp_path, target, link):
    path = tmp_path / "review.jsonl"
    other = tmp_path / "other"
    before = json.dumps(FIRST).encode()
    other.write_bytes(before)
    dest = path if target == "data" else path.with_name(path.name + ".lock")
    if link == "symbolic":
        dest.symlink_to(other)
    else:
        dest.hardlink_to(other)
    with pytest.raises(RecordError):
        learnings.append_learnings([NEXT], str(path))
    assert other.read_bytes() == before
    assert target == "data" or not path.exists()


def test_another_writer_finishing_while_this_one_waits_is_seen(tmp_path, monkeypatch):
    path = tmp_path / "review.jsonl"
    from kalshi_toolbox.utils.records import writer_lock

    @contextmanager
    def after_other_writer(p):
        assert p == path
        p.write_text(json.dumps(FIRST))
        with writer_lock(p):
            yield

    monkeypatch.setattr(learnings, "writer_lock", after_other_writer, raising=False)
    assert learnings.append_learnings([FIRST, NEXT], str(path)) == [NEXT]
    assert learnings.load_learnings(str(path), strict=True) == [FIRST, NEXT]


def test_simultaneous_writers_keep_exactly_one_shared_claim(tmp_path):
    path = tmp_path / "review.jsonl"
    workers = 6
    barrier = Barrier(workers, timeout=8)

    def worker(i):
        barrier.wait()
        return learnings.append_learnings([FIRST, dict(NEXT, claim=f"case-{i}")], str(path))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = list(pool.map(worker, range(workers)))
    assert sum(row == FIRST for batch in answers for row in batch) == 1
    assert sum(map(len, answers)) == workers + 1
    saved = learnings.load_learnings(str(path), strict=True)
    assert len(saved) == workers + 1
    assert {row["claim"] for row in saved} == {"first", *(f"case-{i}" for i in range(workers))}
    if os.name == "posix":
        for file in [path, path.with_name(path.name + ".lock")]:
            assert file.stat().st_mode & 0o077 == 0
