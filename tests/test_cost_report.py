"""Local file inputs for the dashboard and the standalone cost review."""

import json
import os
import pickle
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from kalshi_toolbox import cli
from kalshi_toolbox.clients.llm_types import DailyUsageTracker
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.jobs import evaluate
from kalshi_toolbox.utils.database import DatabaseManager

DAY = date.today().isoformat()
GATEWAY = Path("logs/daily_openrouter_usage.pkl")
LEGACY = Path("logs/daily_ai_usage.pkl")


@pytest.fixture(autouse=True)
def private_copy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings.trading, "daily_ai_cost_limit", 10.0)
    monkeypatch.setattr(evaluate, "get_trading_logger", lambda *_: MagicMock())


def usage(path, cost, requests=1, paused=False, **kwargs):
    path.parent.mkdir(exist_ok=True)
    record = DailyUsageTracker(kwargs.pop("day", DAY), cost, requests, 10.0, paused, **kwargs)
    path.write_bytes(pickle.dumps(record))


@pytest.fixture
async def db():
    result = DatabaseManager("trading_system.db")
    await result.initialize()
    return result


def rows(*values):
    with sqlite3.connect("trading_system.db") as connection:
        connection.executemany("INSERT INTO daily_cost_tracking VALUES (?,?,?,?)", values)


async def test_active_provider_file_is_not_silently_dropped_or_added_twice(db):
    usage(GATEWAY, 4.50, 12)
    usage(LEGACY, 1.10, 3)
    rows((DAY, 1.10, 4, 2), ((date.today() - timedelta(days=2)).isoformat(), 0.70, 2, 1))
    report = await evaluate.analyze_ai_costs(db)
    assert report["daily_costs"][DAY]["cost"] == 4.5
    assert report["weekly_cost"] == pytest.approx(5.2)
    assert report["cost_per_decision"] == 2.25
    assert report["provider_requests_today"] == 12
    assert report["xai_requests_today"] == 3
    assert report["meter_status"] == "different"
    assert any("invoice" in item for item in report["recommendations"])


async def test_active_provider_can_pause_without_legacy_requests(db):
    usage(GATEWAY, 10.0, 8)
    report = await evaluate.analyze_ai_costs(db)
    assert report["trading_paused"] and report["provider_requests_today"] == 8
    assert report["daily_costs"][DAY]["cost"] == 10


@pytest.mark.parametrize("path", [GATEWAY, LEGACY])
@pytest.mark.parametrize("kind", ["invalid", "hold", "pending", "future"])
async def test_corruption_or_pending_uses_no_fake_dollar_value_and_cannot_be_healthy(
    db, path, kind, monkeypatch
):
    usage(path, 10.0, 0, paused=True, unavailable=kind == "hold")
    if kind == "pending":
        Path(str(path) + ".pending").write_bytes(b"")
    if kind == "future":
        usage(path, 10.0, day=(date.today() + timedelta(days=1)).isoformat())
    if kind == "invalid":
        path.write_bytes(b"invalid")
    original = path.read_bytes()
    log = MagicMock()
    monkeypatch.setattr(evaluate, "get_trading_logger", lambda *_: log)
    report = await evaluate.analyze_ai_costs(db)
    assert report["meter_status"] == "unavailable"
    assert report["daily_costs"][DAY]["cost"] == 0.0
    assert report["trading_paused"]
    assert path.read_bytes() == original
    await evaluate.run_evaluation()
    (msg,) = [call for call in log.info.call_args_list if call.args == ("System Health Summary",)]
    assert "REVIEW" in msg.kwargs["status"]
    assert msg.kwargs["daily_budget_used"] == "unavailable"
    assert path.read_bytes() == original


async def test_same_amount_from_three_views_still_counts_once(db, monkeypatch):
    rows((DAY, 1.5, 4, 2))
    for path in (GATEWAY, LEGACY):
        usage(path, 1.5, 6)
    monkeypatch.setattr(pickle, "load", lambda *_: pytest.fail("deserialization"))
    report = await evaluate.analyze_ai_costs(db)
    assert report["meter_status"] == "consistent"
    assert report["daily_costs"][DAY]["cost"] == report["weekly_cost"] == 1.5
    assert not report["trading_paused"]


@pytest.mark.parametrize("bad", [-1.0, "wrong", float("inf")])
@pytest.mark.parametrize("days", [0, 4])
async def test_invalid_database_day_withholds_weekly_cost(db, bad, days):
    rows(((date.today() - timedelta(days=days)).isoformat(), bad, 1, 1))
    result = await evaluate.analyze_ai_costs(db)
    assert result["meter_status"] == "unavailable"
    assert result["weekly_cost"] is None
    assert result["trading_paused"]


async def test_seven_daily_records_have_seven_calendar_dates(db):
    rows(*[((date.today() - timedelta(days=i)).isoformat(), 1.0, 1, 1) for i in range(8)])
    report = await evaluate.analyze_ai_costs(db)
    assert report["weekly_cost"] == 7
    assert report["meter_status"] == "partial"


async def test_future_daily_entry_never_establishes_a_clean_today(db):
    usage(GATEWAY, 1.0)
    usage(LEGACY, 1.0)
    rows((DAY, 1.0, 1, 1), ((date.today() + timedelta(days=1)).isoformat(), 15.0, 1, 1))
    report = await evaluate.analyze_ai_costs(db)
    assert report["weekly_cost"] is None
    assert report["meter_status"] == "unavailable"


def run(capsys, *args, exit_code=0):
    parsed = cli.build_parser().parse_args(["costs", *args, "--json"])
    kind = 0
    try:
        parsed.func(parsed)
    except SystemExit as e:
        kind = e.code
    out = capsys.readouterr()
    assert kind == exit_code and not out.err
    assert str(Path.cwd()) not in out.out
    return json.loads(out.out)


def test_demo_never_inspects_the_working_copy(capsys, monkeypatch):
    from kalshi_toolbox.agent import costs

    monkeypatch.setattr(costs, "read_meter", lambda *_: pytest.fail("unexpected local read"))
    report = run(capsys, "--demo")
    assert report["source"] == "fictional"
    assert report["status"] == "different" and report["amounts"] == {
        "database": 2.1,
        "gateway": 2.142,
        "wrapper": 2.1,
    }
    assert report["invoice_verified"] is False
    assert "total" not in report and not list(Path(".").iterdir())


def test_absent_files_do_not_create_databases_or_claim_zero(capsys):
    folder = Path("private-folder")
    report = run(capsys, "--directory", str(folder), exit_code=1)
    assert report["status"] == "unavailable" and not folder.exists()
    folder.mkdir()
    report = run(capsys, "--directory", str(folder), exit_code=1)
    assert report["status"] == "empty" and "amounts" not in report
    assert not list(folder.iterdir())


async def test_directory_omits_values_and_scope_details_by_default(db, capsys):
    usage(GATEWAY, 4.578, 234)
    usage(LEGACY, 4.578, 234)
    rows((DAY, 4.578, 30, 14))
    before = {p: p.read_bytes() for p in Path(".").rglob("*") if p.is_file()}
    report = run(capsys, "--directory", ".")
    assert report["status"] == "consistent" and report["invoice_verified"] is False
    assert set(report) == {"source", "status", "records", "invoice_verified"}
    assert "4.578" not in str(report) and "234" not in str(report)
    report = run(capsys, "--directory", ".", "--values")
    assert report["amounts"]["database"] == 4.578
    assert report["requests"]["gateway"] == 234
    assert before == {p: p.read_bytes() for p in Path(".").rglob("*") if p.is_file()}


async def test_same_cost_different_request_counts_must_be_explained(db, capsys):
    usage(GATEWAY, 1, 4)
    usage(LEGACY, 1, 3)
    rows((DAY, 1, 1, 1))
    r = run(capsys, "--directory", ".", "--values", exit_code=1)
    assert r["status"] == "different" and r["requests"] == {"gateway": 4, "wrapper": 3}


@pytest.mark.parametrize("reason", ["bad", "active", "linked", "stale", "partial", "busy", "lost"])
async def test_incomplete_review_has_no_private_totals(db, reason, capsys):
    rows((DAY, 4.0, 1, 1))
    usage(GATEWAY, 4.0)
    if reason == "bad":
        GATEWAY.write_bytes(b"damaged")
    if reason == "active":
        Path("trading_system.db-wal").touch()
    if reason == "linked":
        os.link(GATEWAY, Path("copy"))
    if reason == "stale":
        usage(GATEWAY, 1, day=(date.today() - timedelta(days=1)).isoformat())
    if reason == "busy":
        Path(str(GATEWAY) + ".pending").write_bytes(b"pending")
    if reason == "lost":
        Path("trading_system.db").unlink()
    r = run(capsys, "--directory", ".", "--values", exit_code=1)
    assert r["status"] in {"unavailable", "partial"}
    assert "amounts" not in r and "requests" not in r


def test_cli_requires_explicit_input():
    for args in [[], ["--val"], ["--directory", ""], ["--demo", "--directory", "."]]:
        with pytest.raises(SystemExit) as exc:
            cli.build_parser().parse_args(["costs", *args])
        assert exc.value.code == 2


async def test_evaluation_log_does_not_include_private_amounts_or_positions(db, monkeypatch):
    log = MagicMock()
    monkeypatch.setattr(evaluate, "get_trading_logger", lambda *_: log)
    rows((DAY, 5.25, 2, 1))
    await evaluate.run_evaluation()
    for call in log.info.call_args_list:
        assert not {
            "open_positions",
            "total_trades",
            "total_pnl",
            "avg_pnl",
            "avg_hours_held",
            "win_rate",
            "today_cost",
            "weekly_cost",
            "recommendations",
            "cost_per_decision",
        }.intersection(call.kwargs)
    assert "5.25" not in str(log.mock_calls)


async def test_failed_evaluation_cannot_log_exception_text(monkeypatch):
    log = MagicMock()
    monkeypatch.setattr(evaluate, "get_trading_logger", lambda *_: log)

    async def broken(_):
        raise ValueError("private note")

    monkeypatch.setattr(evaluate, "analyze_ai_costs", broken)
    await evaluate.run_evaluation()
    assert log.error.called and "private note" not in str(log.mock_calls)
