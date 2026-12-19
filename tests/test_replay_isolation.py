"""A simulator must never append to an account ledger or carry state across runs."""
import json

import pytest

from kalshi_toolbox.sim import replay
from tests.test_sim import T0, row, buy_yes


@pytest.mark.parametrize(
    "existing",
    [
        "risk_governor_state.json",
        "decision_journal.jsonl",
        "governor_audit.jsonl",
        "settlements.jsonl",
    ],
)
async def test_existing_records_are_never_a_replay_workspace(tmp_path, existing):
    target = tmp_path / existing
    target.write_text("sensitive existing state")
    with pytest.raises(ValueError, match="fresh"):
        await replay([(T0, [row()])], buy_yes, {}, workdir=tmp_path)
    assert target.read_text() == "sensitive existing state" and list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("alias", [False, True])
async def test_runtime_directory_is_off_limits_even_if_empty(tmp_path, monkeypatch, alias):
    runtime = tmp_path / "account"
    runtime.mkdir()
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(runtime))
    link = tmp_path / "alias"
    link.symlink_to(runtime)
    with pytest.raises(ValueError, match="runtime"):
        await replay([(T0, [row()])], buy_yes, {}, workdir=link if alias else runtime)
    assert not list(runtime.iterdir())


async def test_a_second_run_cannot_reuse_the_journal(tmp_path):
    await replay([(T0, [row()])], buy_yes, {}, workdir=tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="fresh"):
        await replay([(T0, [row()])], buy_yes, {}, workdir=tmp_path)
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}


async def test_history_is_complete_and_each_staging_read_is_bounded(tmp_path, monkeypatch):
    from kalshi_toolbox.agent import submissions

    reads = []
    original = submissions.read_records

    def track(path, **kwargs):
        result = original(path, **kwargs)
        reads.append(len(result))
        return result

    monkeypatch.setattr(submissions, "read_records", track)
    result = await replay([(T0, [row(str(i)) for i in range(20)])], buy_yes, {}, workdir=tmp_path)
    history = tmp_path / "decision_journal.jsonl"
    records = [json.loads(line) for line in history.read_text().splitlines()]
    assert len(result.entries) == len(records) == 20
    assert {r["order_id"] for r in records} == {f"SIM-{i}" for i in range(1, 21)}
    assert len({r["client_order_id"] for r in records}) == 20
    assert all(r["submission_route"] == "simulation" for r in records)
    assert max(reads) == 1
    assert not any(p.is_dir() for p in tmp_path.iterdir())


async def test_simulation_keeps_ambiguous_evidence_and_refuses_to_finish(tmp_path, monkeypatch):
    from kalshi_toolbox.sim.exchange import SimExchange

    async def ambiguous(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(SimExchange, "place_order", ambiguous)
    with pytest.raises(ValueError, match="receipt"):
        await replay([(T0, [row(), row("B")])], buy_yes, {}, workdir=tmp_path)
    record = json.loads((tmp_path / "decision_journal.jsonl").read_text())
    assert record["status"] == "pending" and record["submission_route"] == "simulation"


async def test_repeated_simulated_request_cannot_create_a_result(tmp_path, monkeypatch):
    import uuid

    monkeypatch.setattr(uuid, "uuid4", lambda: "duplicate")
    with pytest.raises(ValueError, match="receipt"):
        await replay([(T0, [row(), row("B")])], buy_yes, {}, workdir=tmp_path)


async def test_history_edit_during_run_invalidates_the_comparison(tmp_path):
    history = tmp_path / "decision_journal.jsonl"

    def external_edit(market):
        history.write_text("external modification")
        return buy_yes(market)

    with pytest.raises(ValueError, match="history changed"):
        await replay([(T0, [row()])], external_edit, {}, workdir=tmp_path)
    assert history.read_text() == "external modification"
    receipt = json.loads((tmp_path / ".simulation-request.jsonl").read_text())
    assert receipt["submission_route"] == "simulation" and receipt["order_id"] == "SIM-1"
