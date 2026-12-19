"""End-to-end paper scans with real ingestion, sizing, filters and SQLite."""
import asyncio
import json
import os
import sqlite3
from datetime import datetime
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.clients.llm_types import TradingDecision
from kalshi_toolbox.jobs import decide
from kalshi_toolbox.paper import runner, tracker
from kalshi_toolbox.utils.database import Market, Position
from tests.test_paper_public import example, stamp

KEY = "DEMO-ABC"


@pytest.fixture
def session(tmp_path, monkeypatch):
    from kalshi_toolbox.clients import kalshi_client, xai_client
    from kalshi_toolbox.data import sentiment_analyzer
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tracker, "DB_PATH", str(tmp_path / "study.db"))

    def forbidden(*args, **kwargs):
        pytest.fail("private exchange, model or news client reached")

    monkeypatch.setattr(kalshi_client.KalshiClient, "__init__", forbidden)
    monkeypatch.setattr(xai_client, "XAIClient", forbidden)
    monkeypatch.setattr(sentiment_analyzer, "SentimentAnalyzer", forbidden)
    data = example()
    reader = AsyncMock()
    reader.get_market.return_value = {"market": data}
    monkeypatch.setattr(runner, "PublicMarkets", lambda: reader)
    return reader, data


def forecast(path="local.json", **kw):
    data = dict(ticker=KEY, action="BUY", side="YES", limit_price=59,
                confidence=.86, reasoning="Example estimate")
    with open(path, "w", encoding="utf-8") as out:
        json.dump(dict(data, **kw), out)
    return path


@pytest.mark.asyncio
@pytest.mark.parametrize("side,cents,price", [("YES", 59, .59), ("NO", 44, .44)])
async def test_full_typed_pipeline_uses_correct_ask_and_one_signal(session, side, cents, price, tmp_path):
    client, _ = session
    source = forecast(side=side, limit_price=cents)
    assert await runner.scan_and_log(KEY, decision=source) == 1
    (signal,) = tracker.get_all_signals()
    assert signal["side"] == side and signal["entry_price"] == price
    assert signal["outcome"] == "pending"
    assert signal["reasoning"] == "Example estimate"
    assert signal["market_id"] == KEY
    assert signal["strategy"] == "paper-input"
    assert client.get_market.await_count == 2
    client.close.assert_awaited_once()
    assert not (tmp_path / "trading_system.db").exists()
    assert not (tmp_path / "logs").exists()
    with sqlite3.connect(tracker.analysis_path()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM positions").fetchone()[0] == 0
        assert conn.execute("SELECT SUM(total_ai_cost) FROM daily_cost_tracking").fetchone()[0] == 0
    assert await runner.scan_and_log(KEY, decision=source) == 0
    assert client.get_market.await_count == 2


@pytest.mark.asyncio
async def test_explicit_provider_sees_asks_and_empty_portfolio_only(session, monkeypatch):
    from kalshi_toolbox.clients import xai_client
    provider = AsyncMock()
    provider.get_trading_decision.return_value = TradingDecision("BUY", "NO", .83, 44, "fixture")
    monkeypatch.setattr(xai_client, "XAIClient", lambda db_manager: provider)
    assert await runner.scan_and_log(KEY, allow_provider=True) == 1
    kw = provider.get_trading_decision.await_args.kwargs
    assert kw["portfolio_data"] == {}
    assert kw["market_data"]["yes_price"] == .59 and kw["market_data"]["no_price"] == .44
    assert not provider.search.called
    provider.close.assert_awaited_once()
    assert tracker.get_pending_signals()[0]["strategy"] == "paper-provider"


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [None, RuntimeError("sensitive detail")])
async def test_no_provider_result_is_a_visible_failure_and_clients_close(session, monkeypatch, result):
    from kalshi_toolbox.clients import xai_client
    provider = AsyncMock()
    provider.get_trading_decision.return_value = None
    provider.get_trading_decision.side_effect = result
    monkeypatch.setattr(xai_client, "XAIClient", lambda db_manager: provider)
    with pytest.raises(runner.ScanError, match="could not"):
        await runner.scan_and_log(KEY, allow_provider=True)
    session[0].close.assert_awaited_once()
    provider.close.assert_awaited_once()
    assert not tracker.get_pending_signals()


@pytest.mark.asyncio
@pytest.mark.parametrize("side,change", [
    ("YES", {"yes_ask_dollars": "0.60", "no_bid_dollars": "0.40"}),
    ("NO", {"yes_bid_dollars": "0.55", "no_ask_dollars": "0.45"}),
    ("NO", {"yes_bid_size_fp": "0.99"}),
    ("YES", {"yes_ask_size_fp": "0.90"}),
])
async def test_second_read_loses_liquidity_or_exceeds_first_price(session, side, change):
    client, row = session
    client.get_market.side_effect = [{"market": row}, {"market": dict(row, **change)}]
    assert await runner.scan_and_log(KEY, decision=forecast(side=side)) == 0
    assert client.get_market.await_count == 2 and not tracker.get_all_signals()


@pytest.mark.asyncio
async def test_better_price_is_not_retroactively_granted(session):
    client, row = session
    new = dict(row, yes_ask_dollars="0.5700", no_bid_dollars="0.4300")
    client.get_market.side_effect = [{"market": row}, {"market": new}]
    assert await runner.scan_and_log(KEY, decision=forecast()) == 1
    assert tracker.get_pending_signals()[0]["entry_price"] == .59


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [
    {"event_ticker": "X"}, {"rules_primary": "Changed"}, {"close_time": stamp(9000)},
    {"status": "closed"}, {"ticker": "OTHER"}, {"yes_ask_dollars": None},
])
async def test_contract_changed_or_second_read_unusable(session, change):
    client, row = session
    client.get_market.side_effect = [{"market": row}, {"market": dict(row, **change)}]
    with pytest.raises(runner.ScanError):
        await runner.scan_and_log(KEY, decision=forecast())
    client.close.assert_awaited_once()
    assert not tracker.get_all_signals()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [
    {"yes_sub_title": "Before noon"}, {"no_sub_title": "By noon"}, {"subtitle": "Next month"},
    {"early_close_condition": "Close early"}, {"floor_strike": 12}, {"cap_strike": 42},
    {"quote_time": stamp(-45)}, {"quote_time": None}, {"quote_timestamp": stamp(-40)},
])
async def test_second_quote_is_not_older_or_a_different_contract(session, change):
    reader, row = session
    first = dict(row, quote_time=stamp(-1))
    second = dict(first, **change)
    reader.get_market.side_effect = [{"market": first}, {"market": second}]
    with pytest.raises(runner.ScanError):
        await runner.scan_and_log(KEY, decision=forecast())
    assert reader.get_market.await_count == 2
    assert not tracker.get_all_signals()


@pytest.mark.asyncio
async def test_clock_cannot_disappear_on_the_second_read(session):
    reader, row = session
    reader.get_market.side_effect = [{"market": dict(row, quote_time=stamp(-1))}, {"market": row}]
    with pytest.raises(runner.ScanError):
        await runner.scan_and_log(KEY, decision=forecast())
    assert not tracker.get_all_signals()


@pytest.mark.asyncio
async def test_specific_market_question_reaches_provider_and_ledger(session, monkeypatch):
    from kalshi_toolbox.clients import xai_client
    session[1].update(title="Arrival time", yes_sub_title="Before noon", no_sub_title="At noon or later")
    provider = AsyncMock()
    provider.get_trading_decision.return_value = TradingDecision("BUY", "NO", .83, 44)
    monkeypatch.setattr(xai_client, "XAIClient", lambda db_manager: provider)
    assert await runner.scan_and_log(KEY, allow_provider=True) == 1
    question = provider.get_trading_decision.await_args.kwargs["market_data"]["title"]
    assert "Before noon" in question and "At noon or later" in question
    assert tracker.get_pending_signals()[0]["market_title"] == question


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [{"title": "?" * 501}, {"rules_primary": "X" * 4001}])
async def test_provider_does_not_receive_truncated_market_terms(session, change):
    session[1].update(change)
    with pytest.raises(runner.ScanError):
        await runner.scan_and_log(KEY, allow_provider=True)
    assert not tracker.get_all_signals()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [
    {"market_id": "OTHER"}, {"live": True}, {"side": "buy"}, {"entry_price": .575},
    {"entry_price": 59}, {"quantity": 0}, {"quantity": 1.5}, {"status": "closed"},
    {"confidence": True}, {"confidence": float("nan")}, {"id": 6}, {"exit_order_id": "other"},
])
async def test_only_fresh_non_live_positions_at_exact_dollar_ask(session, monkeypatch, change):
    async def fake(market, db_manager, xai_client, kalshi_client, **kwargs):
        assert isinstance(market, Market)
        assert market.yes_price == .59 and market.no_price == .44
        assert (await kalshi_client.get_balance())["balance"] == 100_000
        assert not (await kalshi_client.get_positions())["market_positions"]
        assert not hasattr(kalshi_client, "place_order")
        base = dict(market_id=KEY, side="YES", entry_price=.59, timestamp=datetime.now(),
                    quantity=2, confidence=.86)
        return Position(**dict(base, **change))
    monkeypatch.setattr(decide, "make_decision_for_market", fake)
    with pytest.raises(runner.ScanError):
        await runner.scan_and_log(KEY, decision=forecast())
    assert not tracker.get_all_signals()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [
    {"ticker": "OTHER"}, {"action": "SELL"}, {"confidence": True}, {"confidence": 55},
    {"confidence": float("nan")}, {"limit_price": .59}, {"limit_price": None},
    {"limit_price": False}, {"amount": 50}, {"side": ""}, {"reasoning": []},
])
async def test_invalid_file_never_requests_a_market(session, change):
    with pytest.raises(runner.ScanError):
        await runner.scan_and_log(KEY, decision=forecast(**change))
    session[0].get_market.assert_not_awaited()


@pytest.mark.asyncio
async def test_limit_is_whole_cents_and_below_the_ask_does_not_pass(session):
    assert await runner.scan_and_log(KEY, decision=forecast(limit_price=58)) == 0
    assert session[0].get_market.await_count == 1
    assert not tracker.get_all_signals()


@pytest.mark.asyncio
async def test_interruption_does_not_get_converted_to_no_signal(session):
    session[0].get_market.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await runner.scan_and_log(KEY, decision=forecast())
    session[0].close.assert_awaited_once()


@pytest.mark.asyncio
async def test_cli_defaults_no_disk_or_network_and_reports_private_dashboard_next_to_db(session, tmp_path, capsys):
    assert await runner.main([]) == 0
    assert "--allow-provider" in capsys.readouterr().out
    session[0].get_market.assert_not_awaited()
    assert not list(tmp_path.iterdir())
    assert await runner.main(["--scan", KEY, "--decision", forecast()]) == 0
    page = tmp_path / "study.db.review.html"
    assert page.is_file() and "fictional ferry" in page.read_text()
    if os.name != "nt":
        assert not page.stat().st_mode & 0o077


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [
    ["--scan", KEY], ["--loop"], ["--allow-provider"], ["--allow-p", "--scan", KEY],
    ["--stats", "--allow-provider"], ["--settle", "--scan", KEY, "--allow-provider"],
    ["--scan", KEY, "--allow-provider", "--decision", "x"],
    ["--scan", KEY, "--decision", "x", "--loop"],
    ["--scan", KEY, "--allow-provider", "--loop", "--interval", "0"],
])
async def test_cli_rejects_implicit_payments_and_contradictory_actions(session, args):
    with pytest.raises(SystemExit) as err:
        await runner.main(args)
    assert err.value.code == 2
    session[0].get_market.assert_not_awaited()


@pytest.mark.asyncio
async def test_settlement_failure_preserves_pending_and_reports_it_without_raw_error(session, capsys):
    client, _ = session
    tracker.log_signal(KEY, "Ferry", "YES", .59, .86, "Fictional")
    client.get_market.side_effect = RuntimeError("sensitive detail")
    assert await runner.main(["--settle"]) == 1
    out = capsys.readouterr()
    assert "pending" in out.err and "sensitive detail" not in out.out + out.err
    assert len(tracker.get_pending_signals()) == 1
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_decision_file_is_size_bounded_and_rejects_duplicate_fields(session, tmp_path):
    path = tmp_path / "input.json"
    for contents in ['{"side": "NO", "side":"YES", "ticker":"DEMO-ABC", "action":"BUY", '
                     '"confidence":0.9,"limit_price":59}', " " * 16_500]:
        path.write_text(contents)
        assert await runner.main(["--scan", KEY, "--decision", str(path)]) == 1
    session[0].get_market.assert_not_awaited()


@pytest.mark.asyncio
async def test_scan_stops_before_paid_call_on_invalid_volume(session, monkeypatch, capsys):
    session[1]["volume_fp"] = "NaN"
    assert await runner.main(["--scan", KEY, "--allow-provider"]) == 1
    session[0].close.assert_awaited_once()
    assert "could not" in capsys.readouterr().err


def test_exit_calculation_keeps_documented_defaults_on_missing_volatility():
    outcome = decide.calculate_dynamic_exit_strategy(.8, None, 1, .35, .14)
    assert outcome["max_hold_hours"] == 48
    assert outcome["take_profit_price"] == pytest.approx(.55)
    assert outcome["stop_loss_price"] == pytest.approx(.25)
