"""A new feed of settlements cannot replace missing decision evidence."""

import json
import os
from pathlib import Path

import pytest

from kalshi_toolbox.agent.journal import DEFAULT_JOURNAL_PATH, load_journal, write_journal
from kalshi_toolbox.agent.policy import DEFAULT_POLICY_PATH, load_policy
from kalshi_toolbox.agent.settle import DEFAULT_SETTLEMENTS_PATH
from tests.test_cli_improve_edge import FakeKalshi, JOURNAL, LOSSES, _raw, improve  # noqa: F401


def prime(improve):
    write_journal([dict(r, method="fixture", rationale="local notes") for r in JOURNAL])
    improve(FakeKalshi(LOSSES))
    assert any(b["label"] == "fixture" for b in load_policy()["blocks"])
    return Path(DEFAULT_POLICY_PATH).read_bytes()


@pytest.mark.parametrize("dry", [True, False])
@pytest.mark.parametrize("additional", [0, 8])
def test_loss_of_journal_keeps_gate_even_when_count_does_not_shrink(improve, additional, dry):
    original = prime(improve)
    Path(DEFAULT_JOURNAL_PATH).rename("saved.jsonl")
    more = [_raw(f"OTHER-{i}") for i in range(additional)]
    data, err = improve(FakeKalshi(LOSSES + more), dry=dry, as_json=True)
    assert data["gate_kept"] and data["gate_reason"] == "history_changed"
    assert data["diff"]["removed_blocks"] == []
    assert "saved gate kept" in err and "history" in err
    assert Path(DEFAULT_POLICY_PATH).read_bytes() == original
    assert not Path(DEFAULT_JOURNAL_PATH).exists()


@pytest.mark.parametrize("field,value", [
    ("method", "different"), ("ticker", "OTHER"), ("est_prob", 0.50),
    ("category", ""), ("side", "yes"), ("count", 1),
    ("order_id", "unknown"), ("price", 0.01), ("outcome", {"won": True, "pnl": 99}),
])
def test_revised_inputs_require_review(improve, field, value):
    original = prime(improve)
    rows = load_journal()
    rows[1][field] = value
    write_journal(rows)
    data, _ = improve(FakeKalshi(), as_json=True)
    assert data["gate_kept"] and data["gate_reason"] == "history_changed"
    assert Path(DEFAULT_POLICY_PATH).read_bytes() == original


def test_new_outcomes_allow_a_real_unblock_and_keep_internals_private(improve):
    original = prime(improve)
    opening = json.loads(original)
    assert "local notes" not in original.decode()
    assert opening.get("_history")
    assert os.name != "posix" or not (Path(DEFAULT_POLICY_PATH).stat().st_mode & 0o077)
    winners = [_raw(f"KXL-W{i}", result="no", revenue=1000) for i in range(48)]
    preview, _ = improve(FakeKalshi(winners), as_json=True, dry=True)
    assert Path(DEFAULT_POLICY_PATH).read_bytes() == original
    applied, _ = improve(FakeKalshi(winners), as_json=True)
    assert applied["policy"] == preview["policy"]
    assert "_history" not in json.dumps(applied)
    assert applied["gate_kept"] is False and applied["gate_reason"] is None
    assert [r["label"] for r in applied["diff"]["removed_blocks"]] == ["KXL"]
    assert [r["label"] for r in load_policy()["blocks"]] == ["fixture"]


def test_reordering_or_additional_notes_do_not_erase_history(improve):
    prime(improve)
    rows = load_journal()
    rows.reverse()
    rows[0]["rationale"] = "different notes"
    write_journal(rows)
    data, _ = improve(FakeKalshi(LOSSES), as_json=True)
    assert not data["gate_kept"] and data["diff"]["removed_blocks"] == []


def test_loss_of_underlying_settlements_keeps_gate_with_journal_intact(improve):
    original = prime(improve)
    Path(DEFAULT_SETTLEMENTS_PATH).rename("archive.jsonl")
    data, _ = improve(FakeKalshi(), as_json=True)
    assert data["gate_kept"] and data["gate_reason"] == "history_changed"
    assert Path(DEFAULT_POLICY_PATH).read_bytes() == original


@pytest.mark.parametrize("file", [DEFAULT_JOURNAL_PATH, DEFAULT_SETTLEMENTS_PATH])
def test_incomplete_rows_stop_improve_before_any_mutation(improve, file):
    original = prime(improve)
    p = Path(file)
    with p.open("ab") as f:
        f.write(b'{"bad":true,"bad":false}\n')
    damaged = p.read_bytes()
    with pytest.raises(SystemExit) as error:
        improve(FakeKalshi([_raw("OTHER")]))
    assert error.value.code == 1 and p.read_bytes() == damaged
    assert Path(DEFAULT_POLICY_PATH).read_bytes() == original


@pytest.mark.parametrize("bad", [None, {}, True, {"version": 1}, {"version": 2}])
def test_broken_history_is_not_a_legacy_policy(improve, bad):
    prime(improve)
    path = Path(DEFAULT_POLICY_PATH)
    raw = json.dumps(dict(load_policy(), _history=bad))
    path.write_text(raw)
    client = FakeKalshi()
    with pytest.raises(SystemExit) as error:
        improve(client)
    assert error.value.code == 1 and client.closed == 0
    assert path.read_text() == raw


def test_gate_replaced_during_pull_cannot_be_overwritten(improve):
    prime(improve)
    path = Path(DEFAULT_POLICY_PATH)
    replacement = json.dumps({"blocks": [{"dimension": "method", "label": "test", "reason": "hold"}]})

    class Replaced(FakeKalshi):
        async def close(self):
            path.write_text(replacement)
            await super().close()

    with pytest.raises(SystemExit) as error:
        improve(Replaced())
    assert error.value.code == 1 and path.read_text() == replacement


def test_duplicate_decisions_are_checked_with_multiplicity(improve):
    write_journal([JOURNAL[0], JOURNAL[0], *JOURNAL[1:]])
    improve(FakeKalshi(LOSSES))
    original = Path(DEFAULT_POLICY_PATH).read_bytes()
    rows = load_journal()
    rows[0] = rows[-1]
    write_journal(rows)
    data, _ = improve(FakeKalshi(LOSSES), as_json=True)
    assert data["gate_kept"] and data["gate_reason"] == "history_changed"
    assert Path(DEFAULT_POLICY_PATH).read_bytes() == original


@pytest.mark.parametrize("file", [DEFAULT_JOURNAL_PATH, DEFAULT_SETTLEMENTS_PATH])
def test_competing_write_during_fetch_prevents_all_replacements(improve, file):
    original = prime(improve)
    paths = [Path(DEFAULT_JOURNAL_PATH), Path(DEFAULT_SETTLEMENTS_PATH)]
    expected = {p: p.read_bytes() for p in paths}
    expected[Path(file)] += b"\n"

    class Competing(FakeKalshi):
        async def close(self):
            Path(file).write_bytes(expected[Path(file)])
            await super().close()

    with pytest.raises(SystemExit) as error:
        improve(Competing([_raw("OTHER")]))
    assert error.value.code == 1
    assert Path(DEFAULT_POLICY_PATH).read_bytes() == original
    assert all(p.read_bytes() == expected[p] for p in paths)


def test_failed_install_preserves_gate_and_can_reuse_new_evidence(improve, monkeypatch):
    from kalshi_toolbox.agent import policy_history

    original = prime(improve)
    previous = policy_history.replace_bytes_locked

    def interrupt(*args):
        raise OSError("interrupted")

    monkeypatch.setattr(policy_history, "replace_bytes_locked", interrupt)
    with pytest.raises(SystemExit) as error:
        improve(FakeKalshi([_raw("OTHER")]))
    assert error.value.code == 1 and Path(DEFAULT_POLICY_PATH).read_bytes() == original
    monkeypatch.setattr(policy_history, "replace_bytes_locked", previous)
    data, _ = improve(FakeKalshi([_raw("OTHER")]), as_json=True)
    assert data["policy"]["meta"]["settled_n"] == 6 and not data["gate_kept"]
    assert len(Path(DEFAULT_SETTLEMENTS_PATH).read_text().splitlines()) == 6


@pytest.mark.parametrize("broken", [
    '{"blocks":[],"blocks":[]}', '{"meta":{"n":NaN}}', '{"meta":{"n":1e500}}',
])
def test_ambiguous_policy_is_preserved_before_fetch(improve, broken):
    path = Path(DEFAULT_POLICY_PATH)
    path.parent.mkdir(parents=True)
    path.write_text(broken)
    client = FakeKalshi()
    with pytest.raises(SystemExit) as error:
        improve(client)
    assert error.value.code == 1 and client.closed == 0
    assert path.read_text() == broken


def test_repeated_page_does_not_manufacture_extra_evidence(improve):
    rows = LOSSES + LOSSES
    dry, _ = improve(FakeKalshi(rows), dry=True, as_json=True)
    assert not Path(DEFAULT_POLICY_PATH).parent.exists()
    wet, _ = improve(FakeKalshi(rows), as_json=True)
    assert dry["policy"] == wet["policy"] and wet["policy"]["meta"]["settled_n"] == 5
    assert len(Path(DEFAULT_SETTLEMENTS_PATH).read_text().splitlines()) == 5


def test_a_void_recorded_as_a_loss_by_an_earlier_release_keeps_its_fingerprint():
    from kalshi_toolbox.agent.policy_history import history

    old, new = ({"ticker": "V", "outcome": {"won": won, "pnl": 0.0}} for won in (False, None))
    assert history([old], []) == history([new], [])
