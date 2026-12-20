"""Private account previews must never write a baseline or disclose a halt note."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from kalshi_toolbox import cli
from kalshi_toolbox.agent.report import render_report
from kalshi_toolbox.agent.toolbelt import account_brief
from kalshi_toolbox.clients import kalshi_client
from kalshi_toolbox.risk.risk_governor import RiskGovernor

NOW = datetime(2026, 11, 20, 8, tzinfo=timezone.utc)
NOTE = "fictional private halt note"


def snapshot(tmp_path):
    return {
        p.relative_to(tmp_path): (
            p.stat().st_ino,
            p.stat().st_mtime_ns,
            p.read_bytes() if p.is_file() else None,
        )
        for p in tmp_path.rglob("*")
    }


class Client:
    def __init__(self, cents=10000, change=None):
        self.balance = cents
        self.change = change
        self.reads = 0
        self.closed = False

    async def get_balance(self):
        self.reads += 1
        return {"balance": self.balance, "portfolio_value": 0}

    async def get_positions(self, **params):
        return {"market_positions": [], "cursor": ""}

    async def get_orders(self, **params):
        if self.change:
            self.change()
        return {"orders": [], "cursor": ""}

    async def close(self):
        self.closed = True


@pytest.fixture
def guard():
    return RiskGovernor(clock=lambda: NOW, max_daily_loss_pct=5, max_drawdown_pct=15)


def seed(guard, day=NOW, start=10000, peak=10000):
    guard.save_state(
        dict(date=day.date().isoformat(), sod_equity_cents=start, peak_equity_cents=peak)
    )


def page(brief):
    return render_report(
        date=NOW.date().isoformat(), equity=brief, settle_summary={}, edge={}, policy=None
    )


@pytest.mark.parametrize(
    "situation,reason",
    [
        ("new", "BASELINE_MISSING"),
        ("yesterday", "BASELINE_STALE"),
        ("future", "BASELINE_STALE"),
        ("unfunded", "BASELINE_MISSING"),
        ("invalid", "STATE_CORRUPT"),
    ],
)
async def test_a_brief_never_creates_or_replaces_an_unusable_baseline(
    tmp_path, guard, situation, reason
):
    if situation in ("yesterday", "future"):
        seed(guard, day=NOW + timedelta(days=1 if situation == "future" else -1))
    elif situation == "unfunded":
        seed(guard, start=0)
    elif situation == "invalid":
        guard.state_path.parent.mkdir(parents=True)
        guard.state_path.write_text(NOTE)
    before = snapshot(tmp_path)
    result = await account_brief(Client(), governor=guard)
    assert snapshot(tmp_path) == before and guard.dispatch_state is None
    risk = result["governor"]
    assert risk["preview"] and risk["halted"] and risk["reasons"] == [reason]
    assert risk["daily_pnl_cents"] is None and risk["drawdown_pct"] is None
    assert "governor" in result["read_errors"]
    assert NOTE not in json.dumps(result) and str(tmp_path) not in json.dumps(result)
    text = page(result)
    assert "Equity change today" not in text and "Drawdown from peak" not in text
    assert "Governor halted | YES" in text and "read-only preview" in text


@pytest.mark.parametrize(
    "cash,expected",
    [
        (10500, []),
        (10000, []),
        (9501, []),
        (9500, ["DAILY_LOSS"]),
        (8500, ["DAILY_LOSS", "DRAWDOWN"]),
    ],
)
async def test_same_day_values_include_both_limits_without_writing_or_arming_dispatch(
    tmp_path, guard, cash, expected
):
    seed(guard)
    before = snapshot(tmp_path)
    client = Client(cash)
    report = await account_brief(client, governor=guard)
    assert client.reads == 1 and snapshot(tmp_path) == before and guard.dispatch_state is None
    risk = report["governor"]
    assert report["read_errors"] == [] and risk["preview"]
    assert risk["halted"] == bool(expected) and risk["reasons"] == expected
    assert risk["daily_pnl_cents"] == cash - 10000
    assert risk["peak_equity_cents"] == max(cash, 10000)
    assert "read-only preview" in page(report)


@pytest.mark.parametrize("when", ["before", "appears", "removed"])
async def test_manual_stop_at_either_end_wins_without_copying_its_note(when, guard):
    seed(guard)
    if when != "appears":
        guard.trip_manual_halt(NOTE)

    def change():
        if when == "appears":
            guard.trip_manual_halt(NOTE)
        if when == "removed":
            guard.clear_manual_halt()

    result = await account_brief(Client(9000, change), governor=guard)
    assert result["governor"]["halted"]
    assert result["governor"]["reasons"] == ["MANUAL_HALT", "DAILY_LOSS"]
    assert NOTE not in json.dumps(result) and guard.is_manually_halted() == (when != "removed")


@pytest.mark.parametrize("event", ["writer", "midnight", "directory", "limit"])
async def test_older_observations_cannot_use_a_newer_baseline(guard, event, tmp_path, monkeypatch):
    seed(guard)

    def change():
        if event == "writer":
            seed(guard, peak=12000)
        elif event == "midnight":
            guard._clock = lambda: NOW + timedelta(days=1)
        elif event == "limit":
            guard.max_drawdown_pct = 10
        else:
            monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path / "separate"))

    report = await account_brief(Client(change=change), governor=guard)
    risk = report["governor"]
    assert risk["halted"] and risk["reasons"] == ["SNAPSHOT_CHANGED"]
    assert risk["daily_pnl_cents"] is None and guard.dispatch_state is None
    if event == "writer":
        assert guard.load_state()["peak_equity_cents"] == 12000


async def test_actual_zero_and_a_failed_read_are_distinct(guard, tmp_path):
    seed(guard)
    before = snapshot(tmp_path)
    zero = await account_brief(Client(0), governor=guard)
    failed = await account_brief(Client(None), governor=guard)
    assert zero["governor"]["halted"] and failed["governor"]["halted"]
    assert zero["governor"]["drawdown_pct"] == 100 and "100.0%" in page(zero)
    assert failed["governor"]["drawdown_pct"] is None
    assert failed["read_errors"] == ["balance"] and "100.0%" not in page(failed)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("command", [["brief"], ["report", "--stdout"]])
@pytest.mark.parametrize("initial", [False, True])
def test_installed_command_paths_do_not_persist_a_baseline_or_print_stop_text(
    tmp_path, monkeypatch, capsys, command, initial
):
    monkeypatch.chdir(tmp_path)
    guard = RiskGovernor()
    if initial:
        seed(guard, day=datetime.now(timezone.utc))
        guard.trip_manual_halt(NOTE)
    before = snapshot(tmp_path)
    client = Client(20000)
    monkeypatch.setattr(kalshi_client, "KalshiClient", lambda: client)
    args = cli.build_parser().parse_args(command)
    args.func(args)
    output = capsys.readouterr()
    assert client.closed and client.reads == 1
    assert NOTE not in output.out + output.err and str(tmp_path) not in output.out
    assert snapshot(tmp_path) == before
    if command[0] == "brief":
        assert json.loads(output.out)["governor"]["preview"]
    else:
        assert "read-only preview" in output.out


@pytest.mark.parametrize("event", ["balance", "positions", "orders"])
async def test_cancellation_during_paging_leaves_no_baseline(tmp_path, guard, event):
    import asyncio

    async def cancel(**kwargs):
        raise asyncio.CancelledError

    client = Client()
    setattr(client, "get_" + event, cancel)
    before = snapshot(tmp_path)
    with pytest.raises(asyncio.CancelledError):
        await account_brief(client, governor=guard)
    assert before == snapshot(tmp_path) and guard.dispatch_state is None


async def test_a_preview_does_not_replace_an_existing_check_result(guard, tmp_path):
    await guard.check(current_equity_cents=10000)
    original = guard.dispatch_state
    assert original is not None
    before = snapshot(tmp_path)
    result = await account_brief(Client(11000), governor=guard)
    assert result["governor"]["preview"] and result["governor"]["peak_equity_cents"] == 11000
    assert original is guard.dispatch_state and before == snapshot(tmp_path)
    assert guard.load_state()["peak_equity_cents"] == 10000


async def test_unreadable_stop_is_still_a_stop(guard, tmp_path):
    seed(guard)
    guard.halt_flag_path.symlink_to(tmp_path / "absent")
    result = await account_brief(Client(), governor=guard)
    assert result["governor"]["halted"] and result["governor"]["reasons"] == ["MANUAL_HALT"]
    assert guard.halt_flag_path.is_symlink() and not (tmp_path / "absent").exists()


async def test_unusable_local_settings_do_not_leak_the_bad_path(monkeypatch):
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", NOTE)
    client = Client()
    with pytest.raises(ValueError) as failure:
        await account_brief(client)
    assert NOTE not in str(failure.value) and client.reads == 0


@pytest.mark.parametrize("fault", ["open", "close"])
async def test_brief_tool_withholds_connection_details(monkeypatch, fault):
    pytest.importorskip("mcp")
    from kalshi_toolbox import mcp_server

    class Broken(Client):
        def __init__(self):
            if fault == "open":
                raise RuntimeError(NOTE)
            super().__init__()

        async def close(self):
            if fault == "close":
                raise RuntimeError(NOTE)

    monkeypatch.setattr(kalshi_client, "KalshiClient", Broken)
    with pytest.raises(RuntimeError) as failure:
        await mcp_server.brief()
    assert (
        str(failure.value) == "Account preview unavailable. Verify local settings and connection."
    )
    assert failure.value.__suppress_context__


async def test_private_brief_warning_reaches_the_report_without_identifiers(tmp_path, guard):
    class Incomplete(Client):
        async def get_positions(self, **params):
            return {"market_positions": [{"ticker": "SAMPLE-PRIVATE"}], "cursor": ""}

    seed(guard)
    before = snapshot(tmp_path)
    brief = await account_brief(Incomplete(), governor=guard)
    assert "SAMPLE-PRIVATE" in str(brief["read_errors"])
    rendered = page(brief)
    assert "Account review required" in rendered
    assert "Governor halted | YES" in rendered
    assert "SAMPLE-PRIVATE" not in rendered and "Equity change today" not in rendered
    assert snapshot(tmp_path) == before
