"""Policy IO and races on temporary local files with fake account reads."""
import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from kalshi_toolbox.agent.policy import DEFAULT_POLICY_PATH, load_policy, save_policy
from kalshi_toolbox.agent.toolbelt import place_guarded_order
from kalshi_toolbox.utils.records import RecordError
from tests.test_agent_toolbelt import _Governor, _MarketClient, _NoMarketClient
from tests import test_cli_improve_edge as fixtures
from tests.test_cli_improve_edge import FakeKalshi, LOSSES

improve = fixtures.improve


BLOCK = {"blocks": [{"dimension": "category", "label": "KXL"}]}


def guard(client, policy, journal, dry=True):
    return asyncio.run(
        place_guarded_order(
            client,
            ticker="KXL-X",
            side="no",
            count=1,
            price=0.95,
            est_prob=0.97,
            governor=_Governor(),
            dry=dry,
            policy_path=str(policy),
            journal_path=str(journal),
        )
    )


@pytest.mark.parametrize(
    "raw",
    [
        b'{"blocks":[{"dimension":"category","label":"KXL"}],"blocks":[]}',
        b'{"meta":{"n":1,"n":2}}',
        b'{"meta":{"count":NaN}}',
        b'{"meta":{"count":1e999}}',
        b'{"meta":{"settled_n":true}}',
        b'{"meta":{"settled_n":4,"journal_settled_n":5}}',
        b'{"meta":{"version":false}}',
        b'{"meta":null}',
        b'{"blocks":[{"dimension":"method","label":"example","n":-1}]}',
        b'{"warnings":[{"dimension":"side","label":"yes","n":0}]}',
        b'{"haircuts":[{"lo":0,"hi":1,"shrink_to":0,"n":"1"}]}',
        b"\xff",
        b"{",
        b"null",
        b"[]",
        b'{"haircuts":[{"lo":0,"hi":1,"band":[],"shrink_to":0}]}',
    ],
)
def test_unreadable_policy_is_never_absent_or_overwritten(tmp_path, raw):
    path = tmp_path / "gate.json"
    path.write_bytes(raw)
    assert guard(_NoMarketClient(), path, tmp_path / "j")["reason"] == "policy_unreadable"
    with pytest.raises(RecordError):
        save_policy({}, str(path))
    assert path.read_bytes() == raw


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "dangling", "directory", "lock"])
def test_gate_and_its_lock_cannot_alias_other_files(tmp_path, kind):
    path, other = tmp_path / "gate.json", tmp_path / "other"
    if kind != "dangling":
        other.write_text("{}")
    if kind == "hardlink":
        os.link(other, path)
    elif kind == "directory":
        path.mkdir()
    elif kind == "lock":
        (tmp_path / "gate.json.lock").symlink_to(other)
    else:
        path.symlink_to(other)
    if kind != "lock":
        assert guard(_NoMarketClient(), path, tmp_path / "j")["reason"] == "policy_unreadable"
    with pytest.raises(RecordError):
        save_policy(BLOCK, str(path))
    if kind == "dangling":
        assert not other.exists()
    else:
        assert other.read_text() == "{}"


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_private_random_temporary_name_preserves_an_unrelated_file(tmp_path):
    path, other = tmp_path / "gate.json", tmp_path / "other"
    other.write_text("unchanged")
    (tmp_path / "gate.json.tmp").symlink_to(other)
    save_policy(BLOCK, str(path))
    assert other.read_text() == "unchanged"
    assert not (path.stat().st_mode & 0o077)
    assert not ((tmp_path / "gate.json.lock").stat().st_mode & 0o077)
    assert load_policy(str(path)) == BLOCK


@pytest.mark.parametrize(
    "invalid", [{"blocks": 1}, {"meta": {"n": float("nan")}}, {"blocks": [None]}]
)
def test_bad_new_policy_cannot_erase_a_rule(tmp_path, invalid):
    path = str(tmp_path / "gate.json")
    save_policy(BLOCK, path)
    with pytest.raises(RecordError):
        save_policy(invalid, path)
    assert load_policy(path) == BLOCK


@pytest.mark.parametrize("old", [None, {}, BLOCK])
def test_two_independent_derived_gates_cannot_replace_the_same_snapshot(tmp_path, old):
    path = str(tmp_path / "g")
    if old is not None:
        save_policy(old, path)
    barrier = Barrier(2)

    def write(tag):
        expected = load_policy(path)
        barrier.wait(timeout=10)
        try:
            save_policy({"meta": {"tag": tag}}, path, expected=expected)
        except RecordError:
            return None
        return tag

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(write, [1, 2]))
    assert results.count(None) == 1
    assert load_policy(path)["meta"]["tag"] in results


def test_bool_and_count_are_different_for_compare_and_swap(tmp_path):
    path = str(tmp_path / "g")
    save_policy({"meta": {"v": True}}, path)
    with pytest.raises(RecordError):
        save_policy(BLOCK, path, expected={"meta": {"v": 1}})
    assert load_policy(path)["meta"]["v"] is True


def test_failed_rename_preserves_original_and_cleans_temp(tmp_path, monkeypatch):
    path = tmp_path / "g"
    save_policy(BLOCK, str(path))
    before = set(tmp_path.iterdir())

    def fail(*args):
        raise OSError("private target")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises((RecordError, OSError)):
        save_policy({}, str(path))
    assert set(tmp_path.iterdir()) == before
    assert load_policy(str(path)) == BLOCK


@pytest.mark.parametrize("change", ["replace", "create", "unlink", "corrupt", "link"])
@pytest.mark.parametrize("dry", [False, True])
def test_policy_change_during_market_read_prevents_an_intent(tmp_path, change, dry):
    path, journal = tmp_path / "gate", tmp_path / "journal"
    if change != "create":
        save_policy({}, str(path))

    class Race(_MarketClient):
        async def get_balance(self):
            if change == "unlink":
                path.unlink()
            elif change == "corrupt":
                path.write_text("private")
            elif change == "link":
                path.unlink()
                path.symlink_to(tmp_path / "missing")
            else:
                save_policy(BLOCK, str(path))
            return await super().get_balance()

    client = Race()
    result = guard(client, path, journal, dry=dry)
    assert result["reason"] == "policy_changed"
    assert "private" not in str(result)
    assert not client.placed and not journal.exists()


@pytest.mark.parametrize("dry", [False, True])
@pytest.mark.parametrize("unconfirmed", [1, "yes"])
def test_policy_review_requires_a_boolean_confirmation(tmp_path, monkeypatch, dry, unconfirmed):
    path, journal = tmp_path / "gate", tmp_path / "journal"
    monkeypatch.setattr("kalshi_toolbox.agent.policy.policy_matches", lambda *args: unconfirmed)
    client = _MarketClient()
    result = guard(client, path, journal, dry=dry)
    assert not result["ok"] and result["reason"] == "policy_changed"
    assert not client.placed and not journal.exists()


def test_improve_wont_overwrite_a_policy_changed_during_exchange_read(improve):
    class Race(FakeKalshi):
        async def _make_authenticated_request(self, *args, **kwargs):
            save_policy(BLOCK)
            return await super()._make_authenticated_request(*args, **kwargs)

    with pytest.raises(RecordError):
        improve(Race(LOSSES))
    assert load_policy() == BLOCK


@pytest.mark.parametrize("dry", [True, False])
def test_dangling_gate_is_refused_before_pull_or_data_changes(improve, dry):
    p = Path(DEFAULT_POLICY_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.symlink_to("missing")
    before = set(p.parent.iterdir())
    client = FakeKalshi(LOSSES)
    with pytest.raises(SystemExit):
        improve(client, dry=dry)
    assert client.closed == 0
    assert set(p.parent.iterdir()) == before and p.is_symlink()


def test_failure_fallback_redacts_private_errors(improve):
    data, err = improve(FakeKalshi(error=RuntimeError("private details")), as_json=True)
    assert "private details" not in err + json.dumps(data)
    assert "local log" in err


def test_a_block_cannot_disappear_during_a_governor_read(tmp_path):
    path = tmp_path / "gate"
    save_policy(BLOCK, str(path))

    class Race(_Governor):
        async def check(self):
            path.unlink()
            return await super().check()

    result = asyncio.run(
        place_guarded_order(
            _NoMarketClient(),
            ticker="KXL-X",
            side="no",
            count=1,
            price=0.95,
            est_prob=0.97,
            governor=Race(),
            dry=True,
            policy_path=str(path),
        )
    )
    assert result["reason"] in ("blocked_by_policy", "policy_changed")


def test_demo_never_opens_a_private_gate(monkeypatch, tmp_path, capsys):
    from tests.test_cli_learnings_policy import _policy_out

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "kalshi_toolbox.agent.policy.load_policy", lambda *a, **k: pytest.fail("private")
    )
    assert "No active gate" not in _policy_out(capsys, demo=True)


def test_policy_read_distinguishes_an_unreadable_gate(monkeypatch, tmp_path, capsys):
    from tests.test_cli_learnings_policy import _policy_out

    monkeypatch.chdir(tmp_path)
    p = Path(DEFAULT_POLICY_PATH)
    p.parent.mkdir(parents=True)
    p.write_text("corrupt")
    out = _policy_out(capsys)
    assert "unreadable" in out and "No active gate" not in out
