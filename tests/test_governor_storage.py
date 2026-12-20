"""Exercise risk state storage with synthetic cents in disposable directories."""

import asyncio
import json
import os
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from kalshi_toolbox.risk.risk_governor import RiskGovernor, RiskStateCorrupt

BASE = {"date": "2026-01-02", "sod_equity_cents": 1000, "peak_equity_cents": 1000}


def instance(tmp_path):
    return RiskGovernor(
        None,
        state_path=str(tmp_path / "state.json"),
        halt_flag_path=str(tmp_path / "halt"),
        clock=lambda: datetime(2026, 1, 2, tzinfo=timezone.utc),
        max_daily_loss_pct=4,
        max_drawdown_pct=9,
    )


def blocked(governor):
    result = asyncio.run(governor.check(1000))
    assert result.halted and result.reasons[0].startswith("STATE_CORRUPT")
    assert governor.dispatch_state is None


@pytest.mark.parametrize(
    "prefix",
    [
        '"peak_equity_cents":9000,',
        '"sod_equity_cents":1200,',
        '"date":"2026-01-03",',
        '"date":"2026-01-02",',
        '"extra":{"a":1,"a":2},',
        '"schema":2,',
        '"extra":NaN,',
        '"extra":1e999,',
        '"extra":1e-999,',
        '"extra":"' + ("x" * 65536) + '",',
        '"extra":' + ("[" * 1300) + ("]" * 1300) + ",",
    ],
    ids=[
        "peak",
        "opening",
        "future",
        "identical",
        "nested",
        "unsupported-schema",
        "nan",
        "infinite",
        "rounded",
        "oversize",
        "deep",
    ],
)
def test_ambiguous_file_cannot_weaken_a_baseline(tmp_path, prefix):
    g = instance(tmp_path)
    original = ("{" + prefix + json.dumps(BASE)[1:]).encode()
    g.state_path.write_bytes(original)
    blocked(g)
    assert g.state_path.read_bytes() == original
    with pytest.raises(RiskStateCorrupt) as failure:
        g.load_state()
    assert "9000" not in str(failure.value)


@pytest.mark.parametrize("kind", ["directory", "hardlink", "symlink"])
def test_standalone_reader_only_accepts_single_regular_files(tmp_path, kind):
    g = instance(tmp_path)
    src = tmp_path / "other"
    src.write_text(json.dumps(BASE))
    if kind == "directory":
        g.state_path.mkdir()
    elif kind == "hardlink":
        os.link(src, g.state_path)
    else:
        g.state_path.symlink_to(src)
    with pytest.raises(RiskStateCorrupt):
        g.load_state()
    blocked(g)
    assert json.loads(src.read_text()) == BASE


@pytest.mark.parametrize("stage", ["after-read", "before-save", "while-saving", "after-save"])
def test_an_uncoordinated_writer_cannot_donate_its_version_to_a_passing_check(
    tmp_path, monkeypatch, stage
):
    g = instance(tmp_path)
    g.state_path.write_text(json.dumps(BASE))
    replacement = dict(BASE, peak_equity_cents=1600)
    done = []

    def swap():
        if not done:
            done.append(True)
            other = tmp_path / "changed"
            other.write_text(json.dumps(replacement))
            other.replace(g.state_path)

    if stage == "after-read":
        load = g.load_state

        def delayed_read():
            data = load()
            swap()
            return data

        monkeypatch.setattr(g, "load_state", delayed_read)
    elif stage == "while-saving":
        sync = os.fsync

        def delayed_sync(fd):
            sync(fd)
            swap()

        monkeypatch.setattr(os, "fsync", delayed_sync)
    else:
        from kalshi_toolbox.risk import risk_governor

        save = risk_governor.replace_bytes_locked

        def delayed_save(path, data, **kwargs):
            if stage == "before-save":
                swap()
            save(path, data, **kwargs)
            if stage == "after-save":
                swap()

        monkeypatch.setattr(risk_governor, "replace_bytes_locked", delayed_save)
    blocked(g)
    assert done and json.loads(g.state_path.read_text()) == replacement


def test_missing_baseline_becomes_unsafe_when_created_by_another_writer(tmp_path, monkeypatch):
    g = instance(tmp_path)
    current = dict(BASE, peak_equity_cents=2000)

    def overlap():
        g.state_path.write_text(json.dumps(current))
        return {}

    monkeypatch.setattr(g, "load_state", overlap)
    blocked(g)
    assert json.loads(g.state_path.read_text()) == current


def test_writing_an_invalid_state_never_replaces_a_good_copy(tmp_path):
    g = instance(tmp_path)
    g.save_state(BASE)
    old = g.state_path.read_bytes()
    with pytest.raises(RiskStateCorrupt):
        g.save_state(dict(BASE, peak_equity_cents=False))
    assert g.state_path.read_bytes() == old


def test_write_error_stops_dispatch_and_preserves_the_previous_file(tmp_path):
    g = instance(tmp_path)
    g.save_state(BASE)
    original = g.state_path.read_bytes()
    with patch("os.replace", side_effect=OSError("example failure")):
        blocked(g)
    assert g.state_path.read_bytes() == original


def test_durable_state_is_confirmed_before_releasing_a_decision(tmp_path, monkeypatch):
    from kalshi_toolbox.utils import records

    dirs = []
    g = instance(tmp_path)
    sync = records.sync_directory

    def synced(path):
        dirs.append(path)
        return sync(path)

    monkeypatch.setattr(records, "sync_directory", synced)
    decision = asyncio.run(g.check(1000))
    assert not decision.halted
    assert g.dispatch_state is not None and g.dispatch_state.unchanged()
    assert dirs == [tmp_path]
    assert g.load_state() == BASE
    if os.name == "posix":
        assert g.state_path.stat().st_mode & 0o777 == 0o600


def test_file_not_found_mid_read_cannot_reset_an_existing_peak(tmp_path, monkeypatch):
    from kalshi_toolbox.risk import risk_governor

    g = instance(tmp_path)
    g.save_state(dict(BASE, peak_equity_cents=1900))
    original = g.state_path.read_bytes()
    parse = risk_governor.loads
    calls = []

    def interrupted(*args, **kwargs):
        if not calls:
            calls.append(True)
            raise FileNotFoundError
        return parse(*args, **kwargs)

    monkeypatch.setattr(risk_governor, "loads", interrupted)
    blocked(g)
    assert calls and g.state_path.read_bytes() == original


def test_missing_directory_confirmation_blocks_a_saved_decision(tmp_path, monkeypatch):
    from kalshi_toolbox.utils import records

    g = instance(tmp_path)
    g.save_state(BASE)

    def fail_sync(path):
        raise OSError("simulated directory failure")

    monkeypatch.setattr(records, "sync_directory", fail_sync)
    blocked(g)
    assert g.load_state() == BASE
    assert {path.name for path in tmp_path.iterdir()} == {"state.json", "state.json.lock"}


@pytest.mark.parametrize("kind", ["hardlink", "symlink", "directory"])
def test_manual_stop_does_not_write_through_a_link(tmp_path, kind):
    g = instance(tmp_path)
    other = tmp_path / "example"
    other.write_text("keep")
    if kind == "directory":
        g.halt_flag_path.mkdir()
    elif kind == "symlink":
        g.halt_flag_path.symlink_to(other)
    else:
        os.link(other, g.halt_flag_path)
    with pytest.raises(RiskStateCorrupt):
        g.trip_manual_halt("stop")
    assert other.read_text() == "keep"
    assert g.is_manually_halted()


def test_stop_note_is_private_even_under_a_permissive_umask(tmp_path):
    g = instance(tmp_path)
    g.halt_flag_path.write_text("old stop")
    g.halt_flag_path.chmod(0o644)
    g.trip_manual_halt("new stop")
    assert g.halt_flag_path.read_text() == "new stop"
    if os.name == "posix":
        assert g.halt_flag_path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("prior", [None, "existing stop"])
def test_an_interrupted_note_never_removes_the_stop(tmp_path, prior):
    g = instance(tmp_path)
    if prior is not None:
        g.halt_flag_path.write_text(prior)
    with patch("os.replace", side_effect=OSError("interrupted")):
        with pytest.raises(OSError):
            g.trip_manual_halt("new stop")
    assert g.is_manually_halted()
    assert g.halt_flag_path.read_text() == (prior or "")
    decision = asyncio.run(g.check(1000))
    assert decision.halted and decision.reasons[0].startswith("MANUAL_HALT")
