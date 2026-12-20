"""Read and repair paths on invented, disposable account histories."""

import json
import os

import pytest

from kalshi_toolbox.agent.journal import (
    append_decision,
    load_journal,
    make_decision_record,
    write_journal,
)
from kalshi_toolbox.utils.records import RecordError
from tests.test_agent_toolbelt import _FillClient, _submit


@pytest.mark.parametrize("op", ["read", "append", "replace"])
@pytest.mark.parametrize(
    "damage", ["file", "index", "reorder", "name", "duplicate", "privacy", "shared"]
)
async def test_incomplete_restores_never_feed_strict_readers_or_writers(tmp_path, op, damage):
    file = tmp_path / "j.jsonl"
    index = tmp_path / "j.jsonl.requests.jsonl"
    for kind in ("buy", "sell"):
        assert (await _submit(kind, _FillClient({"order_id": kind}), tmp_path))["ok"]
    if damage in ("file", "index"):
        (file if damage == "file" else index).rename(tmp_path / "moved")
    elif damage in ("privacy", "shared"):
        if os.name != "posix":
            pytest.skip("POSIX permissions")
        (index if damage == "privacy" else file).chmod(0o644)
    else:
        a, b = file.read_text().splitlines(keepends=True)
        if damage == "reorder":
            file.write_text(b + a)
        elif damage == "duplicate":
            file.write_text(a + b + b)
        elif damage == "name":
            file.write_text(a + json.dumps(dict(json.loads(b), ticker="CHANGED")) + "\n")
    # Explicit recovery can still inspect parseable rows on a separate copy.
    remaining = load_journal(str(file), strict=False)
    legacy = make_decision_record("OFFSET", "yes", 1, 0.6, order_id="other")

    def contents():
        return tuple(f.read_bytes() if f.exists() else None for f in (file, index))

    before = contents()
    with pytest.raises(RecordError):
        if op == "read":
            load_journal(str(file), strict=True)
        elif op == "append":
            append_decision(legacy, str(file))
        else:
            write_journal([*remaining, legacy], str(file), expected=remaining)
    assert before == contents()


@pytest.mark.parametrize("expected", [True, False])
@pytest.mark.parametrize("change", ["remove", "resize", "market", "tag"])
async def test_reconciliation_cannot_erase_issued_terms(tmp_path, change, expected):
    assert (await _submit("buy", _FillClient({"order_id": "receipt"}), tmp_path))["ok"]
    file = tmp_path / "j.jsonl"
    prior = load_journal(str(file), strict=True)
    modified = [prior[0].copy()]
    if change == "remove":
        modified = []
    elif change == "resize":
        modified[0]["count"] += 1
    elif change == "market":
        modified[0]["ticker"] = "OTHER"
    else:
        del modified[0]["request_index"]
    with pytest.raises(RecordError):
        write_journal(modified, str(file), expected=prior if expected else None)
    assert load_journal(str(file), strict=True) == prior


async def test_adding_evidence_preserves_all_indexed_requests(tmp_path):
    assert (await _submit("buy", _FillClient({"order_id": "receipt"}), tmp_path))["ok"]
    file = tmp_path / "j.jsonl"
    prior = load_journal(str(file), strict=True)
    saved = tmp_path / "j.jsonl.requests.jsonl"
    index = saved.read_bytes()
    updated = [dict(prior[0], outcome={"won": False, "pnl": -0.1})]
    write_journal(updated, str(file), expected=prior)
    extra = make_decision_record("SAMPLE", "yes", 2, 0.2, order_id="another")
    append_decision(extra, str(file))
    assert load_journal(str(file), strict=True) == [*updated, extra]
    assert index == saved.read_bytes()


def test_manual_append_cannot_issue_an_index_entry(tmp_path):
    file = tmp_path / "j.jsonl"
    with pytest.raises(RecordError):
        append_decision({"request_index": 1}, str(file))
    assert not file.exists()
