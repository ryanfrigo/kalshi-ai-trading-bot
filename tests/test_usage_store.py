"""Local accounting only. No provider requests and no real working directory."""

import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from kalshi_toolbox.clients.llm_types import DailyUsageTracker
from kalshi_toolbox.clients.openrouter_client import OpenRouterClient
from kalshi_toolbox.clients.xai_client import XAIClient
from kalshi_toolbox.config.settings import settings


@pytest.fixture(autouse=True)
def workspace(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings.trading, "daily_ai_cost_limit", 10.0)


@pytest.fixture(params=[OpenRouterClient, XAIClient])
def make(request):
    def factory():
        c = request.param(api_key="test")
        c.logger = MagicMock()
        return c

    return factory


async def test_sibling_charges_accumulate_after_both_checked(make):
    one, two = make(), make()
    assert await one._check_daily_limits()
    assert await two._check_daily_limits()
    one._update_daily_cost(4.5)
    two._update_daily_cost(5.5)
    fresh = make()
    assert fresh.daily_tracker.total_cost == 10
    assert fresh.daily_tracker.request_count == 2
    assert not await fresh._check_daily_limits()


def today(days=0):
    return (datetime.now() + timedelta(days=days)).date().isoformat()


def save(name, **kw):
    record = DailyUsageTracker(**{"date": today(), **kw})
    Path(name).write_bytes(pickle.dumps(record))


def test_competing_threads_merge_increments(make):
    clients = [make() for _ in range(8)]

    def apply(c):
        for i in range(5):
            c._update_daily_cost(0.125)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(apply, clients))
    end = make().daily_tracker
    assert (end.total_cost, end.request_count) == (5, 40)
    assert all(not c._budget_write_failed for c in clients)


@pytest.mark.parametrize("protocol", [4, 5])
@pytest.mark.parametrize("stamp", [None, datetime(2022, 1, 3, 13, 32, 1, 5000, fold=1)])
async def test_read_canonical_older_wire_format_without_unpickling(
    make, monkeypatch, protocol, stamp
):
    c = make()
    old = DailyUsageTracker(today(), 1.35, 9, 10, False, stamp)
    del old.unavailable
    Path(c.usage_file).write_bytes(pickle.dumps(old, protocol=protocol))
    monkeypatch.setattr(pickle, "load", lambda *_: pytest.fail("unsafe read"))
    monkeypatch.setattr(pickle, "loads", lambda *_: pytest.fail("unsafe read"))
    assert await c._check_daily_limits()
    assert c.daily_tracker.total_cost == 1.35
    assert c.daily_tracker.request_count == 9
    assert c.daily_tracker.last_exhausted_time == stamp


@pytest.mark.parametrize(
    "kw",
    [
        {"date": today(1)},
        {"date": "wrong"},
        {"total_cost": -1},
        {"total_cost": True},
        {"request_count": -1},
        {"request_count": 0.5},
        {"is_exhausted": 0},
        {"total_cost": "0"},
        {"last_exhausted_time": "unknown"},
        {"daily_limit": None},
    ],
)
async def test_bad_data_preserved_and_invalid_hold_survives_a_cap_change(make, monkeypatch, kw):
    c = make()
    save(c.usage_file, **kw)
    path = Path(c.usage_file)
    previous = path.read_bytes()
    assert not await c._check_daily_limits()
    (evidence,) = path.parent.glob("*.invalid")
    assert evidence.read_bytes() == previous
    assert evidence.stat().st_mode & 0o077 == 0
    monkeypatch.setattr(settings.trading, "daily_ai_cost_limit", 100.0)
    assert not await make()._check_daily_limits()
    assert make().daily_tracker.unavailable


@pytest.mark.parametrize("link", ["hard", "symbolic", "parent", "lock"])
async def test_reject_aliases_without_modifying_target(make, link):
    other = Path("other")
    other.mkdir()
    sentinel = other / "file"
    save(sentinel, total_cost=0.3)
    original = sentinel.read_bytes()
    if link == "parent":
        Path("logs").symlink_to(other, target_is_directory=True)
        c = make()
    else:
        c = make()
        path = Path(c.usage_file)
        if link == "hard":
            os.link(sentinel, path)
        elif link == "symbolic":
            path.symlink_to(sentinel.absolute())
        elif link == "lock":
            lock = Path(str(path) + ".lock")
            lock.unlink(missing_ok=True)
            lock.symlink_to(sentinel.absolute())
    assert not await c._check_daily_limits()
    c._update_daily_cost(0.4)
    assert c._budget_write_failed and sentinel.read_bytes() == original


@pytest.mark.parametrize("broken", ["large", "suffix", "truncated"])
async def test_abnormal_file_never_treated_as_empty(make, broken):
    c = make()
    path = Path(c.usage_file)
    active = pickle.dumps(DailyUsageTracker(today(), 1.0))
    data = {"large": b"x" * 9000, "suffix": active + b"x", "truncated": active[:-1]}[broken]
    path.write_bytes(data)
    assert not await make()._check_daily_limits()
    assert path.read_bytes() == data or any(
        p.read_bytes() == data for p in path.parent.glob("*.invalid")
    )


async def test_charge_not_erased_on_failed_replace(make, monkeypatch):
    c = make()
    assert await c._check_daily_limits()
    path = Path(c.usage_file)
    assert path.stat().st_mode & 0o077 == 0
    c._update_daily_cost(1.25)
    original = path.read_bytes()

    def interrupt(*args):
        raise OSError("private detail")

    monkeypatch.setattr(os, "replace", interrupt)
    c._update_daily_cost(0.25)
    assert c.daily_tracker.total_cost == 1.5
    assert path.read_bytes() == original
    assert not await c._check_daily_limits()
    assert not any("private detail" in str(v) for v in c.logger.mock_calls)
    assert set(path.parent.iterdir()) == {
        path,
        Path(str(path) + ".lock"),
        Path(str(path) + ".pending"),
    }
    assert not await make()._check_daily_limits()


async def test_missing_or_unknown_pending_file_blocks_new_charge(make):
    c = make()
    assert await c._check_daily_limits()
    initial = Path(c.usage_file).read_bytes()
    marker = Path(c.usage_file + ".pending")
    marker.write_bytes(b"")
    assert not await c._check_daily_limits()
    assert not await make()._check_daily_limits()
    assert Path(c.usage_file).read_bytes() == initial
    assert marker.read_bytes() == b""


async def test_an_interrupted_worker_keeps_other_processes_from_spending(make, tmp_path):
    first = make()
    assert await first._check_daily_limits()
    worker = """
import asyncio, logging, os, sys
sys.path.insert(0, sys.argv[1])
from kalshi_toolbox.clients.budget import DailyBudget, settings
settings.trading.daily_ai_cost_limit = 10.0
client = DailyBudget()
client.usage_file = sys.argv[2]
client.logger = logging.getLogger("worker")
client._budget_write_failed = False
if not asyncio.run(client._check_daily_limits()):
    os._exit(41)
if client._reserve_request() is not None:
    os._exit(42)
"""

    def start():
        command = [
            sys.executable, "-I", "-B", "-c", worker,
            str(Path(__file__).resolve().parents[1]), first.usage_file,
        ]
        return subprocess.run(
            command, cwd=tmp_path, env={"HOME": str(tmp_path)}, timeout=20, capture_output=True
        ).returncode

    assert start() == 42  # Abrupt exit after the durable reservation.
    ticket = Path(first.usage_file + ".pending")
    saved = ticket.read_bytes()
    assert saved and first._reserve_request() is None
    assert start() == 41
    assert not await make()._check_daily_limits()
    assert ticket.read_bytes() == saved


async def test_meter_cannot_move_inside_the_initial_writable_check(make, tmp_path, monkeypatch):
    from kalshi_toolbox.clients import budget

    other = tmp_path / "other"
    other.mkdir()
    client = make()
    writable = budget._writable

    def changed(*args):
        writable(*args)
        monkeypatch.chdir(other)

    monkeypatch.setattr(budget, "_writable", changed)
    assert not await client._check_daily_limits()
    assert not list(other.iterdir())


async def test_changing_working_directory_cannot_escape_a_sibling_hold(make, tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    client = make()
    sibling = make()
    assert await sibling._check_daily_limits()
    hold = sibling._reserve_request()
    assert hold is not None
    marker = Path(sibling.usage_file + ".pending").absolute()
    monkeypatch.chdir(other)
    assert not await client._check_daily_limits()
    assert not list(other.iterdir())
    assert marker.read_bytes() == hold.token


@pytest.mark.parametrize("change", ["relative", "explicit"])
async def test_a_checked_meter_cannot_move_to_an_identical_copy(make, tmp_path, monkeypatch, change):
    client = make()
    assert await client._check_daily_limits()
    original = Path(client.usage_file).absolute()
    other = tmp_path / "other"
    target = other / client.usage_file
    target.parent.mkdir(parents=True)
    target.write_bytes(original.read_bytes())
    if change == "relative":
        monkeypatch.chdir(other)
    else:
        client.usage_file = str(target)
    assert client._reserve_request() is None
    assert not await client._check_daily_limits()
    assert original.read_bytes() == target.read_bytes()
    assert not list(tmp_path.rglob("*.pending"))
    assert list(target.parent.iterdir()) == [target]


async def test_unresolved_cost_does_not_create_a_file_in_a_new_directory(make, tmp_path, monkeypatch):
    client = make()
    assert await client._check_daily_limits()
    hold = client._reserve_request()
    assert hold is not None
    marker = Path(client.usage_file + ".pending").absolute()
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    client._update_daily_cost(1.0, hold=hold)
    assert client._budget_write_failed and marker.read_bytes() == hold.token
    assert not list(other.iterdir())


async def test_rolling_back_available_totals_does_not_reopen_process(make):
    client = make()
    client._update_daily_cost(2)
    save(client.usage_file, total_cost=1, request_count=1)
    assert not await client._check_daily_limits()


@pytest.mark.parametrize("cost", [-1.2, False, float("nan"), float("inf"), None])
async def test_invalid_charge_halts_subsequent_requests(make, cost):
    c = make()
    c._update_daily_cost(0.2)
    c._update_daily_cost(cost)
    assert c.daily_tracker.total_cost == 0.2
    assert not await c._check_daily_limits()
