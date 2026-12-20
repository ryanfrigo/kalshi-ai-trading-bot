"""State integrity tests. Use only the test's private runtime."""
import asyncio
from datetime import datetime, timezone
import json

import pytest

from kalshi_toolbox.risk import risk_governor as rg


DAY = "2026-06-18"
STATE = {"date": DAY, "sod_equity_cents": 10000, "peak_equity_cents": 11000}


def governor(tmp_path, **options):
    options.setdefault("clock", lambda: datetime(2026, 6, 18, tzinfo=timezone.utc))
    return rg.RiskGovernor(state_path=tmp_path / "equity.json",
                           halt_flag_path=tmp_path / "TRADING_HALTED", **options)


def checked(gov, equity=10200):
    return asyncio.run(gov.check(current_equity_cents=equity))


def assert_held(gov, equity=10200):
    decision = checked(gov, equity)
    assert decision.halted and decision.reasons[0].startswith("STATE_")
    assert decision.sod_equity_cents == decision.peak_equity_cents == 0
    report = decision.to_dict()
    assert all(report[k] is None for k in ("daily_pnl_cents", "daily_loss_pct", "drawdown_pct"))


@pytest.mark.parametrize("bad", [
    {"date": ""}, {"date": "20260618"}, {"date": "2026-02-29"}, {"date": "2026-06-19"},
    {"date": "2026-6-18"}, {"sod_equity_cents": "10000"}, {"peak_equity_cents": "11000"},
    {"sod_equity_cents": -0.5}, {"sod_equity_cents": 10000.9}, {"peak_equity_cents": 10999.0},
    {"peak_equity_cents": 2**53}, {"peak_equity_cents": 9999}, {"version": 2},
])
def test_reject_corrupt_or_future_baselines_without_rolling_the_day(tmp_path, bad):
    gov = governor(tmp_path)
    prior = json.dumps({**STATE, **bad}).encode()
    gov.state_path.write_bytes(prior)
    assert_held(gov)
    assert gov.state_path.read_bytes() == prior


@pytest.mark.parametrize("raw", [
    b'{"date":"2026-06-18","sod_equity_cents":13000,"sod_equity_cents":10000,"peak_equity_cents":11000}',
    b'\x80\x81', b'[' * 1200 + b']' * 1200,
    b' ' * 65537 + json.dumps(STATE).encode(),
])
def test_reject_unreadable_or_duplicate_evidence_without_a_replacement(tmp_path, raw):
    gov = governor(tmp_path)
    gov.state_path.write_bytes(raw)
    assert_held(gov)
    assert gov.state_path.read_bytes() == raw


@pytest.mark.parametrize("kind", ["broken", "symlink", "hardlink", "directory"])
def test_reject_unsafe_files_without_touching_targets(tmp_path, kind):
    gov = governor(tmp_path)
    target = tmp_path / "target"
    if kind != "broken":
        target.write_text(json.dumps(STATE))
    if kind == "directory":
        gov.state_path.mkdir()
    elif kind == "hardlink":
        gov.state_path.hardlink_to(target)
    else:
        gov.state_path.symlink_to(target)
    before = gov.state_path.lstat()
    assert_held(gov)
    assert gov.state_path.lstat() == before
    if kind != "broken":
        assert target.read_text() == json.dumps(STATE)
    else:
        assert not target.exists()


def test_new_day_keeps_the_highest_reconciled_peak(tmp_path):
    gov = governor(tmp_path)
    gov.state_path.write_text(json.dumps({**STATE, "date": "2026-06-17"}))
    decision = checked(gov, 9200)
    assert decision.halted and decision.reasons[0].startswith("DRAWDOWN:")
    assert gov.load_state() == {**STATE, "sod_equity_cents": 9200}


def test_clock_reversal_preserves_existing_daily_limits(tmp_path):
    first = governor(tmp_path, clock=lambda: datetime(2026, 6, 19, tzinfo=timezone.utc))
    assert not checked(first).halted
    before = first.state_path.read_bytes()
    assert_held(governor(tmp_path), 10100)
    assert first.state_path.read_bytes() == before


def test_a_competing_writer_blocks_without_overwriting_the_locked_snapshot(tmp_path):
    from kalshi_toolbox.utils.usage_files import writer_lock

    gov = governor(tmp_path)
    gov.state_path.write_text(json.dumps(STATE))
    prior = gov.state_path.read_bytes()
    with writer_lock(gov.state_path):
        assert_held(gov, 16000)
        assert gov.state_path.read_bytes() == prior
    assert not checked(gov, 16000).halted
    assert gov.load_state()["peak_equity_cents"] == 16000


@pytest.mark.parametrize("change", ["replace", "remove", "replace-lock"])
def test_changed_snapshot_during_roll_never_installs_the_stale_result(tmp_path, monkeypatch, change):
    gov = governor(tmp_path)
    assert not checked(gov, 10000).halted
    remember = rg.roll_state
    previous = gov.state_path.read_bytes()
    replacement = json.dumps({**STATE, "peak_equity_cents": 18000}).encode()

    def race(*args, **kwargs):
        if change == "replace":
            gov.state_path.write_bytes(replacement)
        elif change == "remove":
            gov.state_path.unlink()
        else:
            lock = tmp_path / "equity.json.lock"
            lock.rename(tmp_path / "old-lock")
            lock.touch()
        return remember(*args, **kwargs)

    monkeypatch.setattr(rg, "roll_state", race)
    assert_held(gov, 12000)
    if change == "remove":
        assert not gov.state_path.exists()
    else:
        assert gov.state_path.read_bytes() == (previous if change == "replace-lock" else replacement)


def test_missing_state_after_a_successful_write_requires_review(tmp_path):
    gov = governor(tmp_path)
    assert not checked(gov).halted
    gov.state_path.rename(tmp_path / "other")
    assert_held(governor(tmp_path), 5000)
    assert not gov.state_path.exists()


def test_bad_initial_read_does_not_disable_first_good_baseline(tmp_path):
    gov = governor(tmp_path)
    assert checked(gov, 0).halted and not gov.state_path.exists()
    assert not checked(gov).halted
    assert gov.load_state()["sod_equity_cents"] == 10200


@pytest.mark.parametrize("event", ["midnight", "remove", "replace"])
def test_balances_that_span_a_day_or_runtime_change_cannot_start_a_new_baseline(tmp_path, event):
    active = tmp_path / "active"
    active.mkdir()
    clock = [datetime(2026, 6, 18, 23, 59, 59, tzinfo=timezone.utc)]

    class Client:
        async def get_balance(self):
            if event == "midnight":
                clock[0] = datetime(2026, 6, 19, tzinfo=timezone.utc)
            else:
                active.rename(tmp_path / "earlier")
                if event == "replace":
                    active.mkdir()
            return {"balance": 8000, "portfolio_value": 0}

    gov = governor(active, clock=lambda: clock[0], kalshi_client=Client())
    assert not checked(gov, 10000).halted
    prior = gov.state_path.read_bytes()
    decision = asyncio.run(gov.check())
    assert decision.halted and decision.reasons[0].startswith("STATE_")
    if event == "midnight":
        assert gov.state_path.read_bytes() == prior
    else:
        assert (tmp_path / "earlier" / "equity.json").read_bytes() == prior
        assert not gov.state_path.exists()
