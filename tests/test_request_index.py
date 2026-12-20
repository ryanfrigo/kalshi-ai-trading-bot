"""Guarded requests must survive an interrupted rewrite or a stale restore."""

import json
import os

import pytest

from kalshi_toolbox.agent import submissions
from kalshi_toolbox.agent.journal import append_decision, make_decision_record
from kalshi_toolbox.agent.submissions import SubmissionJournal, read_submission_rows
from kalshi_toolbox.utils.records import RecordError
from tests.test_agent_toolbelt import _FillClient, _UnknownClient, _submit


@pytest.mark.parametrize("kind", ["buy", "sell"])
@pytest.mark.parametrize("state", ["timeout", "accepted"])
@pytest.mark.parametrize("change", ["missing", "empty", "rollback", "removed_tag", "wrong_market"])
async def test_loss_of_an_issued_request_blocks_reopening_and_retry(tmp_path, kind, state, change):
    assert (await _submit("buy", _FillClient({"order_id": "old"}), tmp_path))["ok"]
    file = tmp_path / "j.jsonl"
    old = file.read_bytes()
    fake = _UnknownClient({}) if state == "timeout" else _FillClient({"order_id": "recent"})
    received = await _submit(kind, fake, tmp_path)
    assert received["ok"] is (state == "accepted")
    assert len(fake.placed) == 1
    if change == "missing":
        file.rename(tmp_path / "displaced")
    elif change == "empty":
        file.write_bytes(b"")
    elif change == "rollback":
        file.write_bytes(old)
    else:
        first, last = [json.loads(line) for line in file.read_text().splitlines()]
        if change == "removed_tag":
            last.pop("request_index", None)
        else:
            last["ticker"] = "OTHER"
        file.write_text(json.dumps(first) + "\n" + json.dumps(last) + "\n")
    expected = file.read_bytes() if file.exists() else None
    retry = _FillClient({"order_id": "forbidden"})
    result = await _submit(kind, retry, tmp_path)
    assert not retry.placed and not result["ok"]
    assert result["reason"] in ("journal_conflict", "journal_unavailable", "pending_order")
    with pytest.raises(RecordError):
        SubmissionJournal.snapshot(str(file))
    assert expected == (file.read_bytes() if file.exists() else None)


def _paths(tmp_path):
    return tmp_path / "j.jsonl", tmp_path / "j.jsonl.requests.jsonl"


@pytest.mark.parametrize("bad", ["coid:local", "other/page", "order#part", "..", "a" * 129])
async def test_acknowledgement_needs_an_id_the_detail_reader_accepts(tmp_path, bad):
    file, index = _paths(tmp_path)
    original = SubmissionJournal.snapshot(str(file))
    await _submit("buy", _UnknownClient({}), tmp_path)
    [pending] = read_submission_rows(file)
    before = file.read_bytes(), index.read_bytes()
    with pytest.raises(ValueError):
        original.finish(pending, bad)
    assert (file.read_bytes(), index.read_bytes()) == before
    with pytest.raises(submissions.SubmissionHold, match="pending_order"):
        SubmissionJournal.snapshot(str(file))

    # The same intact request can still be resolved with a traceable receipt.
    original.finish(pending, "verified-order")
    [row] = SubmissionJournal.snapshot(str(file)).before
    assert row["order_id"] == "verified-order"


async def test_no_migration_or_new_files_on_read_legacy_records_stay_intact(tmp_path):
    file, index = _paths(tmp_path)
    assert SubmissionJournal.snapshot(str(file)).before == []
    assert not list(tmp_path.iterdir())
    legacy = make_decision_record("SAMPLE", "yes", 1, 0.3, order_id="previous")
    append_decision(legacy, str(file))
    assert SubmissionJournal.snapshot(str(file)).before == [legacy]
    assert not index.exists()
    for action in ("buy", "sell"):
        client = _FillClient({"order_id": action})
        assert (await _submit(action, client, tmp_path, rationale="FICTIONAL PRIVATE EXAMPLE"))[
            "ok"
        ]
    issued = SubmissionJournal.snapshot(str(file)).before
    assert issued[0] == legacy and len(issued) == 3
    if os.name == "posix":
        assert index.stat().st_mode & 0o077 == 0
    saved = [json.loads(line) for line in index.read_text().splitlines()]
    assert len(saved) == 2 and saved[0] != saved[1]
    for item in saved:
        assert set(item) == {"v", "intent"} and item["v"] == 1
        assert len(item["intent"]) == 64 and len(bytes.fromhex(item["intent"])) == 32
    assert "FICTIONAL" not in index.read_text()
    for row in issued[1:]:
        assert row["client_order_id"] not in index.read_text()
        assert row["ticker"] not in index.read_text()


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "empty",
        "blank",
        "invalid",
        "bool",
        "extra",
        "moved",
        "copied",
        "tail",
        "short",
        "link",
        "hardlink",
        "permissions",
        "unused",
    ],
)
async def test_secondary_damage_is_a_hold_and_never_auto_repaired(tmp_path, change):
    if change == "permissions" and os.name != "posix":
        pytest.skip("POSIX permission bits")
    file, index = _paths(tmp_path)
    for action in ("buy", "sell"):
        assert (await _submit(action, _FillClient({"order_id": action}), tmp_path))["ok"]
    lines = index.read_text().splitlines(keepends=True)
    if change in ("missing", "link"):
        saved = tmp_path / "saved"
        index.rename(saved)
        if change == "link":
            index.symlink_to(saved)
    elif change == "hardlink":
        os.link(index, tmp_path / "saved")
    elif change == "permissions":
        index.chmod(0o644)
    elif change == "unused":
        file.write_bytes(b"")
    else:
        index.write_text(
            {
                "empty": "",
                "blank": " \n",
                "invalid": "PRIVATE EXAMPLE",
                "bool": json.dumps(dict(json.loads(lines[0]), v=True)) + "\n" + lines[1],
                "extra": json.dumps(dict(json.loads(lines[0]), debug=True)) + "\n" + lines[1],
                "moved": lines[1] + lines[0],
                "copied": lines[0] * 2,
                "tail": lines[1],
                "short": lines[0],
            }[change]
        )
    before = file.read_bytes()
    other = index.read_bytes() if index.exists() else None
    with pytest.raises(RecordError):
        read_submission_rows(file)
    client = _FillClient({"order_id": "forbidden"})
    result = await _submit("buy", client, tmp_path)
    assert not result["ok"] and not client.placed and "PRIVATE" not in str(result)
    assert file.read_bytes() == before
    assert (index.read_bytes() if index.exists() else None) == other


@pytest.mark.parametrize(
    "key,value",
    [
        ("client_order_id", "changed"),
        ("side", "yes"),
        ("action", "sell"),
        ("order_type", "market"),
        ("price", 0.61),
        ("count", 5.0),
        ("submission_route", "mcp"),
        ("expiration_ts", 2_000_000_001),
        ("reduce_only_ioc", False),
        ("ts", "later"),
        ("request_index", True),
        ("request_index", 2),
    ],
)
async def test_changed_request_is_detected_even_if_json_is_valid(tmp_path, key, value):
    file, _ = _paths(tmp_path)
    assert (await _submit("buy", _FillClient({"order_id": "sent"}), tmp_path))["ok"]
    row = json.loads(file.read_text())
    row[key] = value
    file.write_text(json.dumps(row) + "\n")
    with pytest.raises(RecordError):
        read_submission_rows(file)


@pytest.mark.parametrize("fault", ["before", "during", "after", "lost_after_sync"])
async def test_interrupted_index_write_never_reaches_transport(tmp_path, monkeypatch, fault):
    file, index = _paths(tmp_path)
    original = submissions.append_locked

    def interrupted(path, rows):
        if path != index:
            return original(path, rows)
        if fault == "during":
            original(path, [{"v": 1}])
        if fault in ("after", "lost_after_sync"):
            original(path, rows)
        if fault == "lost_after_sync":
            index.rename(tmp_path / "lost")
            return
        raise OSError("PRIVATE sample fault")

    monkeypatch.setattr(submissions, "append_locked", interrupted)
    client = _FillClient({"order_id": "forbidden"})
    response = await _submit("sell", client, tmp_path)
    assert not response["ok"] and not client.placed and "PRIVATE" not in str(response)
    assert json.loads(file.read_text())["status"] == "pending"
    monkeypatch.setattr(submissions, "append_locked", original)
    assert not (await _submit("buy", client, tmp_path))["ok"] and not client.placed


async def test_index_loss_during_transport_cannot_clear_a_hold(tmp_path):
    file, index = _paths(tmp_path)

    class Interrupted(_FillClient):
        async def place_order(self, **kw):
            index.rename(tmp_path / "lost")
            return await super().place_order(**kw)

    client = Interrupted({"order_id": "response"})
    result = await _submit("sell", client, tmp_path)
    assert len(client.placed) == 1 and result["reason"] == "outcome_unknown"
    assert json.loads(file.read_text())["status"] == "pending"
    assert not index.exists()


async def test_staged_simulation_creates_no_account_index(tmp_path):
    from kalshi_toolbox.sim import replay
    from tests.test_sim import T0, buy_yes, row

    await replay([(T0, [row()])], buy_yes, {}, workdir=tmp_path)
    record = json.loads((tmp_path / "decision_journal.jsonl").read_text())
    assert record["submission_route"] == "simulation" and "request_index" not in record
    assert not list(tmp_path.glob("*.requests.jsonl"))
