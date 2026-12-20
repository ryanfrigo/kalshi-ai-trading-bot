"""A policy read must not hide a change to the two local request files."""

from pathlib import Path
from unittest.mock import patch

import pytest

from kalshi_toolbox.agent import policy, request_index
from kalshi_toolbox.clients.kalshi_client import KalshiAPIError, KalshiClient
from kalshi_toolbox.risk.risk_governor import RUNTIME_DIR_ENV
from tests import test_mcp_mutating as fake
from tests.test_dispatch_window import submit

ex = fake.ex


@pytest.mark.parametrize("file", ["journal", "index"])
@pytest.mark.parametrize("stage", ["reserve", "dispatch"])
async def test_policy_read_cannot_hide_a_concurrent_change(ex, file, stage):
    journal = Path("data/runtime/decision_journal.jsonl")
    index = request_index.index_path(journal)
    path = index if file == "index" else journal
    original = policy.policy_matches
    signed = False
    saved = []

    def sign(self, timestamp, method, endpoint):
        nonlocal signed
        if method == "POST":
            signed = True
        return "fictional"

    def other_writer(*args):
        valid = original(*args)
        if not saved and signed == (stage == "dispatch"):
            path.write_bytes(b"unverified local record\n")
            path.chmod(0o600)
            saved.append([f.read_bytes() if f.exists() else None for f in (journal, index)])
        return valid

    with (
        patch.object(KalshiClient, "_sign_request", sign),
        patch.object(policy, "policy_matches", other_writer),
    ):
        if stage == "reserve":
            result = await submit("trade")
            assert not result["ok"] and result["reason"] == "journal_changed"
        else:
            with pytest.raises(KalshiAPIError, match="^RESERVATION_CHANGED$"):
                await submit("trade")
    assert ex.gets_only() and not ex.posts
    assert not any("historical" in route for _, route, _ in ex.log)
    assert saved == [[f.read_bytes() if f.exists() else None for f in (journal, index)]]


@pytest.mark.parametrize("after_signing", [False, True])
async def test_runtime_uses_the_risk_gate_after_signing(ex, monkeypatch, tmp_path, after_signing):
    other = tmp_path / "another"
    original = policy.policy_matches
    reached = []
    signed = False

    def sign(self, timestamp, method, endpoint):
        nonlocal signed
        if method == "POST":
            signed = True
        return "fictional"

    def switch_dir(*args):
        valid = original(*args)
        if signed == after_signing:
            reached.append(True)
            monkeypatch.setenv(RUNTIME_DIR_ENV, str(other))
        return valid

    with (
        patch.object(policy, "policy_matches", switch_dir),
        patch.object(KalshiClient, "_sign_request", sign),
    ):
        if after_signing:
            with pytest.raises(KalshiAPIError, match="^RISK_GATE_UNAVAILABLE$"):
                await submit("trade")
            assert len(fake._journal_lines()) == 1
        else:
            result = await submit("trade")
            assert not result["ok"] and result["reason"] == "runtime_changed"
            assert not list(tmp_path.rglob("decision_journal.jsonl.requests.jsonl"))
            assert not list(tmp_path.rglob("decision_journal.jsonl"))
    assert reached and not ex.posts and ex.gets_only()
    assert not other.exists()
