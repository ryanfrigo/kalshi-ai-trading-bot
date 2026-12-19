"""Previously used evidence must remain present after a policy rebuild."""

import json
from pathlib import Path

import pytest

from kalshi_toolbox import cli
from kalshi_toolbox.agent import policy
from kalshi_toolbox.agent.journal import load_journal, write_journal
from kalshi_toolbox.agent.policy import DEFAULT_POLICY_PATH, load_policy
from kalshi_toolbox.agent.settle import (
    DEFAULT_SETTLEMENTS_PATH,
    load_settlements,
    record_settlements,
    settlement_pnl,
)
from kalshi_toolbox.utils.records import RecordError
from tests import test_cli_improve_edge as cases
from tests.test_cli_improve_edge import FakeKalshi, JOURNAL, LOSSES, _raw

improve = cases.improve


def seed(improve):
    write_journal(JOURNAL)
    output, _ = improve(FakeKalshi(LOSSES), as_json=True)
    assert not output["gate_kept"]
    return Path(DEFAULT_POLICY_PATH).read_bytes()


@pytest.mark.parametrize("extra", [0, 1, 5])
@pytest.mark.parametrize("dry", [True, False])
def test_disjoint_equal_or_larger_corpus_cannot_remove_a_block(improve, extra, dry):
    before = seed(improve)
    Path(DEFAULT_SETTLEMENTS_PATH).unlink()
    write_journal([cases._buy(f"OTHER-{i}", category="OTHER") for i in range(5 + extra)])
    changed = [_raw(f"OTHER-{i}", result="no", revenue=1000) for i in range(5 + extra)]
    output, _ = improve(FakeKalshi(changed), dry=dry, as_json=True)
    assert output["gate_kept"] and not output["diff"]["removed_blocks"]
    assert output["policy"]["blocks"][0]["label"] == "KXL"
    assert Path(DEFAULT_POLICY_PATH).read_bytes() == before
    assert "evidence" not in output["policy"]["meta"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("category", "OTHER"),
        ("side", "yes"),
        ("method", "new"),
        ("count", 10.0),
        ("price", 0.50),
        ("order_id", "new"),
        ("client_order_id", "new"),
        ("est_prob", 0.80),
        ("outcome", {"pnl": 9000, "won": True}),
        ("outcome", {"pnl": -9, "won": 1}),
        ("voided", True),
        ("ticker", "OTHER-7"),
    ],
)
def test_changed_decision_is_detected_even_if_settlements_unchanged(improve, field, value):
    before = seed(improve)
    rows = load_journal()
    rows[-1][field] = value
    write_journal(rows)
    output, _ = improve(FakeKalshi(), as_json=True)
    assert output["gate_kept"] and Path(DEFAULT_POLICY_PATH).read_bytes() == before


def test_changed_settlement_is_detected_even_if_its_decision_survives(improve):
    before = seed(improve)
    rows = load_settlements()
    # Internally consistent replacement still differs from the saved evidence.
    rows[0].update(pnl=-9.01, fee=0.01)
    Path(DEFAULT_SETTLEMENTS_PATH).write_text("".join(json.dumps(r) + "\n" for r in rows))
    output, _ = improve(FakeKalshi(), as_json=True)
    assert output["gate_kept"] and Path(DEFAULT_POLICY_PATH).read_bytes() == before


def test_unbalanced_settlement_stops_before_any_policy_rebuild(improve):
    before = seed(improve)
    rows = load_settlements()
    rows[0]["pnl"] = 9000
    Path(DEFAULT_SETTLEMENTS_PATH).write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(RecordError, match="settlement cash"):
        improve(FakeKalshi(), as_json=True)
    assert Path(DEFAULT_POLICY_PATH).read_bytes() == before


def test_account_only_settlement_loss_is_detected_without_a_journal(improve):
    improve(FakeKalshi(LOSSES))
    before = Path(DEFAULT_POLICY_PATH).read_bytes()
    Path(DEFAULT_SETTLEMENTS_PATH).unlink()
    output, _ = improve(FakeKalshi(cases.WINS), as_json=True)
    assert output["gate_kept"] and Path(DEFAULT_POLICY_PATH).read_bytes() == before


def test_unrelated_new_rows_and_changed_order_are_allowed(improve):
    seed(improve)
    old = load_policy()
    rows = list(reversed(load_journal()))
    rows[0]["rationale"] = "note only"
    write_journal([cases._buy("NEW-1"), *rows])
    output, _ = improve(FakeKalshi([_raw("NEW-1")]), as_json=True)
    assert not output["gate_kept"]
    assert output["policy"]["meta"]["settled_n"] == 6
    assert "evidence" not in output["policy"]["meta"]
    current = load_policy()["meta"]["evidence"]
    assert set(old["meta"]["evidence"]["decisions"]) < set(current["decisions"])
    assert set(old["meta"]["evidence"]["settlements"]) < set(current["settlements"])
    assert all(token not in str(output) for token in current["decisions"] + current["settlements"])


def test_record_addition_can_legitimately_retire_a_rule(improve):
    seed(improve)
    more = [_raw(f"KXL-N{i}", result="no", revenue=1000) for i in range(50)]
    rows = [cases._buy(f"KXL-N{i}") for i in range(50)]
    write_journal(load_journal() + rows)
    output, _ = improve(FakeKalshi(more), as_json=True)
    assert not output["gate_kept"]
    assert output["diff"]["removed_blocks"]
    assert not load_policy()["blocks"]


@pytest.mark.parametrize(
    "evidence",
    [
        None,
        {},
        [],
        {"version": True, "decisions": [], "settlements": []},
        {"version": 1, "decisions": "abc", "settlements": []},
        {"version": 1, "decisions": ["0" * 63], "settlements": []},
        {"version": 1, "decisions": [], "settlements": [1]},
        {"version": 1, "decisions": [], "settlements": []},
    ],
)
def test_malformed_saved_evidence_can_never_downgrade_to_count_only(improve, evidence):
    seed(improve)
    raw = load_policy()
    raw["meta"]["evidence"] = evidence
    path = Path(DEFAULT_POLICY_PATH)
    path.write_text(json.dumps(raw))
    before = path.read_bytes()
    client = FakeKalshi()
    with pytest.raises(SystemExit):
        improve(client)
    assert client.closed == 0 and path.read_bytes() == before


@pytest.mark.parametrize("target", ["settlements", "journal", "gate"])
def test_inputs_are_still_current_at_the_moment_the_policy_changes(improve, monkeypatch, target):
    before = seed(improve)
    original = policy.derive_policy

    def derive(*args, **kwargs):
        result = original(*args, **kwargs)
        if target == "settlements":
            record_settlements([settlement_pnl(_raw("NEW"))])
        elif target == "journal":
            write_journal(load_journal() + [cases._buy("NEW")])
        else:
            policy.save_policy({"blocks": []})
        return result

    monkeypatch.setattr(policy, "derive_policy", derive)
    with pytest.raises(RecordError):
        improve(FakeKalshi())
    if target == "gate":
        assert load_policy() == {"blocks": []}
    else:
        assert Path(DEFAULT_POLICY_PATH).read_bytes() == before


def test_render_compares_matching_rules_without_printing_private_metadata(improve, capsys):
    seed(improve)
    from tests.test_cli_learnings_policy import _policy_out

    out = _policy_out(capsys)
    assert "differs" not in out and "evidence" not in out


def test_cli_failure_has_no_traceback_or_private_error(monkeypatch, capsys):
    def conflict(_):
        raise RecordError("private evidence")

    monkeypatch.setattr(cli, "cmd_improve", conflict)
    monkeypatch.setattr("sys.argv", ["kalshi-bot", "improve", "--json"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code != 0
    cap = capsys.readouterr()
    assert not cap.out and "private" not in cap.err
    assert "reconcile" in cap.err.lower()
