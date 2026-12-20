"""Saved rule files must not change meaning or disappear during a review."""

import json
from pathlib import Path

import pytest

from kalshi_toolbox.agent import policy
from kalshi_toolbox.risk.risk_governor import RiskGovernor, RiskStateCorrupt
from kalshi_toolbox.utils import records
from kalshi_toolbox.utils.records import RecordError
from tests.test_agent_toolbelt import _NoMarketClient
from tests.test_policy_store import guard

OLDER = {"meta": {"tag": "earlier"}}
NEWER = {"meta": {"tag": "newer"}}


@pytest.mark.parametrize(
    "raw",
    [
        b'{"meta":{"value":0.250000000000000001}}',
        b'{"meta":{"value":1e-9999}}',
        b'{"meta":{"value":9007199254740993.0}}',
        b'{"meta":{"value":-1e-9999}}',
    ],
)
def test_unrepresentable_number_is_never_silently_rewritten(tmp_path, raw):
    path = tmp_path / "rules"
    path.write_bytes(raw)
    assert policy.load_policy(str(path)) is None
    with pytest.raises(RecordError):
        policy.load_policy(str(path), strict=True)
    assert not policy.policy_matches(str(path), json.loads(raw))
    with pytest.raises(RecordError):
        policy.save_policy(NEWER, str(path))
    assert path.read_bytes() == raw
    assert guard(_NoMarketClient(), path, tmp_path / "journal")["reason"] == "policy_unreadable"
    assert not (tmp_path / "journal").exists()


@pytest.mark.parametrize("number", ["1", "1.0", "0.25", "2.50e-1", "0.000", "1e-6"])
def test_representable_values_and_legacy_files_remain_readable(tmp_path, number):
    raw = '{"meta":{"value":' + number + "}}"
    path = tmp_path / "rules"
    path.write_text(raw)
    assert policy.load_policy(str(path), strict=True) == json.loads(raw)
    assert policy.policy_matches(str(path), json.loads(raw))
    policy.save_policy({}, str(path), expected=json.loads(raw))
    assert policy.load_policy(str(path), strict=True) == {}


@pytest.mark.parametrize("change", ["replace", "delete", "touch", "edit"])
@pytest.mark.parametrize("stage", ["decode", "validate"])
def test_rejects_change_before_returning_even_an_identical_object(
    tmp_path, monkeypatch, change, stage
):
    path = tmp_path / "rules"
    raw = json.dumps(OLDER)
    path.write_text(raw)
    key = "loads" if stage == "decode" else "policy_is_well_formed"
    validate = getattr(policy, key)

    def overlap(*args, **kwargs):
        obj = validate(*args, **kwargs)
        if change == "delete":
            path.unlink()
        elif change == "touch":
            path.write_text(raw + " ")
        elif change == "edit":
            path.write_text(json.dumps(NEWER))
        else:
            other = tmp_path / "candidate"
            other.write_text(raw)
            other.replace(path)
        return obj

    monkeypatch.setattr(policy, key, overlap)
    with pytest.raises(RecordError) as err:
        policy.load_policy(str(path), strict=True)
    assert "earlier" not in str(err.value) and str(tmp_path) not in str(err.value)


@pytest.mark.parametrize("prior", [None, OLDER])
@pytest.mark.parametrize("reviewed", [False, True])
def test_an_update_before_temp_write_survives_reconciliation(
    tmp_path, monkeypatch, prior, reviewed
):
    path = tmp_path / "rules"
    if prior is not None:
        path.write_text(json.dumps(prior))
    replace = policy.replace_bytes_locked

    def overlapping_save(target, data, **kwargs):
        path.write_text(json.dumps(NEWER))
        return replace(target, data, **kwargs)

    monkeypatch.setattr(policy, "replace_bytes_locked", overlapping_save)
    with pytest.raises(RecordError):
        policy.save_policy({}, str(path), **({"expected": prior} if reviewed else {}))
    assert policy.load_policy(str(path), strict=True) == NEWER
    assert set(tmp_path.iterdir()) == {path, Path(str(path) + ".lock")}


@pytest.mark.parametrize("fail_at", ["open", "parse"])
def test_an_interrupted_read_never_counts_as_initial_absence(tmp_path, monkeypatch, fail_at):
    path = tmp_path / "rules"
    assert policy.load_policy(str(path), strict=True) is None
    path.write_text(json.dumps(OLDER))

    def fail(*args, **kwargs):
        raise FileNotFoundError("simulated interruption")

    if fail_at == "open":
        monkeypatch.setattr(records, "open_record", fail)
    else:
        parse = policy.loads

        def interrupted_read(payload, **options):
            # The proposed replacement is valid. Only the saved input fails.
            if json.loads(payload) == NEWER:
                return parse(payload, **options)
            fail()

        monkeypatch.setattr(policy, "loads", interrupted_read)
    assert not policy.policy_matches(str(path), None)
    with pytest.raises(RecordError):
        policy.load_policy(str(path), strict=True)
    with pytest.raises(RecordError):
        policy.save_policy(NEWER, str(path), expected=None)
    assert json.loads(path.read_bytes()) == OLDER


def test_baseline_reader_only_treats_initial_absence_as_a_first_run(tmp_path, monkeypatch):
    g = RiskGovernor(state_path=str(tmp_path / "baseline"), halt_flag_path=str(tmp_path / "stop"))
    assert g.load_state() == {}
    baseline = {"date": "2026-02-01", "sod_equity_cents": 100, "peak_equity_cents": 200}
    g.save_state(baseline)

    def fail(*args, **kwargs):
        raise FileNotFoundError("interrupted")

    monkeypatch.setattr("kalshi_toolbox.risk.risk_governor.loads", fail)
    with pytest.raises(RiskStateCorrupt):
        g.load_state()
    assert json.loads(g.state_path.read_bytes()) == baseline


def test_a_large_file_cannot_be_created_or_silently_replaced(tmp_path, monkeypatch):
    path = tmp_path / "rules"
    monkeypatch.setattr(policy, "_MAX_POLICY_BYTES", 512, raising=False)
    oversized = {"meta": {"note": "x" * 512}}
    with pytest.raises(RecordError):
        policy.save_policy(oversized, str(path))
    assert not path.exists()
    original = json.dumps(oversized).encode()
    path.write_bytes(original)
    assert policy.load_policy(str(path)) is None
    with pytest.raises(RecordError):
        policy.save_policy({}, str(path))
    assert path.read_bytes() == original


@pytest.mark.parametrize("after", ["remove", "edit", "truncate"])
def test_success_requires_confirmation_of_the_installed_policy(tmp_path, monkeypatch, after):
    path = tmp_path / "rules"
    path.write_text(json.dumps(OLDER))
    replace = policy.replace_bytes_locked

    def unexpected(target, data, **kwargs):
        replace(target, data, **kwargs)
        if after == "remove":
            path.unlink()
        elif after == "edit":
            path.write_text(json.dumps(NEWER))
        else:
            path.write_bytes(b"{")

    monkeypatch.setattr(policy, "replace_bytes_locked", unexpected)
    with pytest.raises(RecordError):
        policy.save_policy({}, str(path), expected=OLDER)
    if after == "remove":
        assert not path.exists()
    elif after == "edit":
        assert json.loads(path.read_bytes()) == NEWER
    else:
        assert path.read_bytes() == b"{"
