"""Launching a second client elsewhere must not hide local order state."""

from argparse import Namespace
import os

import pytest

from kalshi_toolbox import cli, mcp_server as server
from kalshi_toolbox.agent import journal, learnings, policy, settle
from kalshi_toolbox.risk import risk_governor
from tests import test_mcp_mutating as exchange
from tests.test_cli_improve_edge import FakeKalshi

ex = exchange.ex


def elsewhere(tmp_path, monkeypatch):
    other = tmp_path / "different-launch-folder"
    other.mkdir()
    monkeypatch.chdir(other)
    return other / "data" / "runtime"


@pytest.mark.parametrize("confirm", [False, True])
async def test_second_client_cannot_lose_a_category_block(ex, tmp_path, monkeypatch, confirm):
    exchange._policy(blocks=[{"dimension": "category", "label": "sports", "reason": "test"}])
    unused = elsewhere(tmp_path, monkeypatch)
    result = await server.trade("T-A", "yes", 1, category="sports", confirm=confirm)
    assert ex.posts == []
    assert result["reason"] == "blocked_by_policy"
    assert not unused.exists()


@pytest.mark.parametrize("action", ["buy", "sell"])
async def test_reserved_request_stops_a_second_client(ex, tmp_path, monkeypatch, action):
    journal.append_decision({"ticker": "T-B", "status": "pending", "client_order_id": "reserved"})
    unused = elsewhere(tmp_path, monkeypatch)
    if action == "buy":
        result = await server.trade("T-A", "yes", 1, confirm=True)
    else:
        ex.positions["T-A"] = "2.00"
        result = await server.close("T-A", count=1, confirm=True)
    assert ex.posts == []
    assert result["reason"] == "pending_order"
    assert journal.load_journal()[0]["client_order_id"] == "reserved"
    assert not unused.exists()


@pytest.mark.parametrize("override", [False, True])
def test_default_stores_follow_governor_even_after_import(tmp_path, monkeypatch, override):
    monkeypatch.chdir(tmp_path)
    if override:
        monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path / "configured"))
    root = risk_governor.resolve_state_path().parent
    journal.append_decision({"ticker": "T-A"})
    policy.save_policy({"blocks": []})
    settle.record_settlements([{"ticker": "T-A", "settled_time": "sample"}])
    learnings.append_learnings([{"kind": "test", "claim": "sample"}])
    unused = elsewhere(tmp_path, monkeypatch)
    assert journal.load_journal() == [{"ticker": "T-A"}]
    assert policy.load_policy() == {"blocks": []}
    assert settle.load_settlements() == [{"ticker": "T-A", "settled_time": "sample"}]
    assert learnings.load_learnings() == [{"kind": "test", "claim": "sample"}]
    assert all((root / name).is_file() for name in (
        "decision_journal.jsonl", "edge_policy.json", "settlements.jsonl", "learnings.jsonl",
    ))
    assert not unused.exists()


def test_unreadable_saved_gate_stops_improve_before_any_fetch(tmp_path, monkeypatch):
    from kalshi_toolbox.clients import kalshi_client

    monkeypatch.chdir(tmp_path)
    gate = risk_governor.resolve_state_path().with_name("edge_policy.json")
    gate.parent.mkdir(parents=True)
    gate.write_text("{")
    unused = elsewhere(tmp_path, monkeypatch)
    client = FakeKalshi()
    monkeypatch.setattr(kalshi_client, "KalshiClient", lambda: client)
    with pytest.raises(SystemExit) as error:
        cli.cmd_improve(Namespace(dry=False, json=True))
    assert error.value.code == 1 and client.closed == 0
    assert gate.read_text() == "{" and not unused.exists()


@pytest.mark.parametrize("name", [
    "edge_policy.json", "decision_journal.jsonl", "settlements.jsonl", "learnings.jsonl",
])
@pytest.mark.parametrize("override", [False, True])
async def test_conflicting_legacy_files_refuse_trade_even_with_policy_override(
    ex, tmp_path, monkeypatch, name, override,
):
    old = elsewhere(tmp_path, monkeypatch)
    old.mkdir(parents=True)
    (old / name).write_text("{}")
    if override:
        monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path / "configured"))
    result = await server.trade("T-A", "yes", 1, confirm=True, override_policy=True)
    assert ex.posts == [] and not result["ok"]
    assert result["reason"] == "runtime_conflict"
    assert (old / name).read_text() == "{}"


def test_report_written_privately_beside_the_journal(tmp_path, monkeypatch):
    from kalshi_toolbox.clients import kalshi_client

    def offline():
        raise RuntimeError("offline")

    monkeypatch.setattr(kalshi_client, "KalshiClient", offline)
    root = tmp_path / "configured"
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(root))
    unused = elsewhere(tmp_path, monkeypatch)
    cli.cmd_report(Namespace(stdout=False))
    report = root / "report.md"
    assert report.read_text().strip()
    assert not unused.exists()
    if os.name == "posix":
        assert report.stat().st_mode & 0o077 == 0


def test_demo_policy_never_consults_an_operator_gate(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def unexpected(*args):
        pytest.fail("demo opened private files")

    monkeypatch.setattr(policy, "load_policy", unexpected)
    cli.cmd_policy(Namespace(demo=True, json=False))
    assert "active gate" not in capsys.readouterr().out


def test_override_cannot_hide_the_old_installation_journal(tmp_path, monkeypatch):
    from kalshi_toolbox.agent.runtime import RuntimeConflict

    monkeypatch.chdir(tmp_path)
    journal.append_decision({"status": "pending"})
    unused = elsewhere(tmp_path, monkeypatch)
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path / "new"))
    with pytest.raises(RuntimeConflict):
        journal.load_journal()
    assert not unused.exists() and not (tmp_path / "new").exists()


@pytest.mark.parametrize("load", [
    journal.load_journal, policy.load_policy, settle.load_settlements, learnings.load_learnings,
])
def test_relative_override_is_never_resolved_against_cwd(monkeypatch, load):
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", "data/runtime")
    with pytest.raises(ValueError, match="absolute"):
        load()


def test_report_cannot_overwrite_another_local_file(tmp_path, monkeypatch):
    from kalshi_toolbox.agent.runtime import save_report
    from kalshi_toolbox.utils.usage_files import RecordError

    monkeypatch.chdir(tmp_path)
    victim = tmp_path / "existing.txt"
    victim.write_text("preserve")
    target = risk_governor.resolve_state_path().with_name("report.md")
    target.parent.mkdir(parents=True)
    os.link(victim, target)
    with pytest.raises(RecordError):
        save_report("test")
    assert victim.read_text() == "preserve"
    assert target.samefile(victim)
