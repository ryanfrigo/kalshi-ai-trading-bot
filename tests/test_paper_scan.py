"""One real queue, decision and SQLite ledger. No account or paid provider."""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from kalshi_toolbox.clients import kalshi_client, xai_client
from kalshi_toolbox.jobs import decide, ingest
from kalshi_toolbox.paper import runner, tracker
from kalshi_toolbox.utils import cash_reserves, database, position_limits
from tests.test_decide_paths import _decision, _market


@pytest.fixture
def scan(tmp_path, monkeypatch):
    monkeypatch.setattr(tracker, "DB_PATH", str(tmp_path / "signals.db"))
    db = database.DatabaseManager(db_path=str(tmp_path / "example.db"))
    monkeypatch.setattr(database, "DatabaseManager", lambda: db)
    row = {
        "ticker": "KXT-1", "title": "Example only?", "category": "Politics",
        "status": "active", "volume_fp": "600.00", "rules_primary": "Fixture only.",
        "latest_expiration_time": (datetime.now(timezone.utc) + timedelta(days=3)).isoformat(),
        "yes_bid_dollars": "0.5800", "yes_ask_dollars": "0.6200",
        "no_bid_dollars": "0.3800", "no_ask_dollars": "0.4200",
    }
    fresh = {**row, "yes_bid_dollars": "0.5700", "yes_ask_dollars": "0.5900",
             "no_bid_dollars": "0.4100", "no_ask_dollars": "0.4300",
             "yes_ask_size_fp": "5000.00", "no_ask_size_fp": "5000.00"}
    exchange = SimpleNamespace(
        get_market=AsyncMock(side_effect=[{"market": row}, {"market": fresh}]),
        get_positions=AsyncMock(return_value={"market_positions": [], "cursor": ""}),
        get_balance=AsyncMock(return_value={"balance": 100_000}),
        close=AsyncMock(),
    )
    model = SimpleNamespace(
        get_trading_decision=AsyncMock(return_value=_decision()), close=AsyncMock(),
    )

    async def ingest_one(manager, queue):
        await ingest.process_and_queue_markets([row], manager, queue, set(), MagicMock())

    monkeypatch.setattr(ingest, "run_ingestion", ingest_one)
    monkeypatch.setattr(kalshi_client, "KalshiClient", lambda: exchange)
    monkeypatch.setattr(xai_client, "XAIClient", lambda **kw: model)
    monkeypatch.setattr(cash_reserves, "check_can_trade_with_cash_reserves", AsyncMock(return_value=(True, "ok")))
    monkeypatch.setattr(position_limits, "check_can_add_position", AsyncMock(return_value=(True, "ok")))
    return SimpleNamespace(db=db, row=row, fresh=fresh, exchange=exchange, model=model)


async def test_production_market_and_decision_reach_the_paper_ledger(scan):
    assert await runner.scan_and_log() == 1
    scan.model.get_trading_decision.assert_awaited_once()
    assert scan.model.get_trading_decision.await_args.kwargs["portfolio_data"] == {}
    signal, = tracker.get_all_signals()
    assert signal["market_id"] == "KXT-1" and signal["market_title"] == "Example only?"
    assert signal["side"] == "YES" and signal["entry_price"] == 0.59
    assert signal["confidence"] == 0.85 and signal["outcome"] == "pending"
    assert signal["reasoning"] == "because" and signal["strategy"] == "directional"
    assert not await scan.db.get_open_live_positions()
    scan.model.close.assert_awaited_once()
    scan.exchange.close.assert_awaited_once()
    assert scan.exchange.get_market.await_count == 2


@pytest.mark.parametrize("change", [
    {"ticker": "OTHER"}, {"status": "closed"}, {"error": "bad"},
    {"yes_ask_dollars": "0.61"}, {"yes_ask_dollars": "0.5850"},
    {"yes_ask_size_fp": "0.00"}, {"yes_ask_dollars": None},
])
async def test_signal_needs_an_available_post_decision_quote(scan, change):
    scan.fresh.update(change)
    assert await runner.scan_and_log() == 0
    scan.model.get_trading_decision.assert_awaited_once()
    assert scan.exchange.get_market.await_count == 2
    assert not tracker.get_all_signals()
    scan.model.close.assert_awaited_once()
    scan.exchange.close.assert_awaited_once()


async def test_scan_releases_both_clients_on_cancellation(scan):
    scan.model.get_trading_decision.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await runner.scan_and_log()
    scan.exchange.close.assert_awaited_once()
    scan.model.close.assert_awaited_once()


@pytest.mark.parametrize("change", [
    {"live": True}, {"status": "pending"}, {"id": 1}, {"side": "unknown"},
    {"market_id": "OTHER"}, {"quantity": 0}, {"confidence": float("nan")},
    {"confidence": 0.53}, {"entry_price": 60}, {"strategy": "manual_sync"},
])
async def test_mismatched_or_non_proposal_never_reaches_a_quote(scan, monkeypatch, change):
    terms = dict(market_id="KXT-1", side="YES", entry_price=0.6, quantity=1,
                 confidence=0.8, timestamp=datetime.now(), live=False)
    proposal = database.Position(**{**terms, **change})
    callback = AsyncMock(return_value=proposal)
    monkeypatch.setattr(decide, "make_decision_for_market", callback)
    assert await runner.scan_and_log() == 0
    callback.assert_awaited_once()
    scan.exchange.get_market.assert_not_awaited()
    assert not tracker.get_all_signals()


async def test_pending_signal_does_not_charge_for_a_second_forecast(scan):
    tracker.log_signal("KXT-1", "Open example", "NO", 0.4, 0.7, "example")
    assert await runner.scan_and_log() == 0
    scan.model.get_trading_decision.assert_not_awaited()
    scan.exchange.get_market.assert_not_awaited()
    assert len(tracker.get_all_signals()) == 1


async def test_pending_check_is_atomic_when_multiple_scans_finish_together(scan):
    def save():
        return tracker.log_signal("KXT-1", "Example", "YES", 0.55, 0.8, "", skip_pending=True)

    tracker.get_pending_signals()  # initialize schema
    ids = await asyncio.gather(*(asyncio.to_thread(save) for _ in range(6)))
    assert sum(i is not None for i in ids) == 1
    assert len(tracker.get_pending_signals()) == 1


async def test_mutated_proposal_during_quote_read_is_not_logged(scan, monkeypatch):
    proposal = database.Position("KXT-1", "YES", 0.60, 1, datetime.now(), confidence=0.90)
    monkeypatch.setattr(decide, "make_decision_for_market", AsyncMock(return_value=proposal))

    async def quote(ticker):
        proposal.live = True
        return {"market": scan.fresh}

    scan.exchange.get_market.side_effect = quote
    assert await runner.scan_and_log() == 0
    scan.exchange.get_market.assert_awaited_once()
    assert not tracker.get_pending_signals()


@pytest.mark.parametrize("kwargs", [
    {"ticker": ""}, {"ticker": "../OTHER"}, {"ticker": "a/b"},
    {"max_markets": 0}, {"max_markets": -1}, {"max_markets": True},
    {"max_markets": 1.5},
])
async def test_invalid_scan_bounds_stop_before_ingestion(scan, kwargs, monkeypatch):
    request = AsyncMock()
    monkeypatch.setattr(ingest, "run_ingestion", request)
    with pytest.raises(ValueError):
        await runner.scan_and_log(**kwargs)
    request.assert_not_awaited()
    scan.model.get_trading_decision.assert_not_awaited()


async def test_explicit_market_filter_precedes_paid_decisions(scan, monkeypatch):
    async def ingest_two(manager, queue, market_ticker):
        assert market_ticker == "KXT-1"
        await queue.put(_market(mid="OTHER"))
        await queue.put(_market(mid="KXT-1"))

    monkeypatch.setattr(ingest, "run_ingestion", ingest_two)
    assert await runner.scan_and_log(ticker="KXT-1", max_markets=1) == 1
    scan.model.get_trading_decision.assert_awaited_once()
    signal, = tracker.get_all_signals()
    assert signal["market_id"] == "KXT-1"


async def test_scan_bound_counts_attempts_even_if_the_decision_fails(scan, monkeypatch):
    async def ingest_three(manager, queue):
        for market in ("ONE", "TWO", "THREE"):
            await queue.put(_market(mid=market))

    callback = AsyncMock(side_effect=[RuntimeError(), None, None])
    monkeypatch.setattr(ingest, "run_ingestion", ingest_three)
    monkeypatch.setattr(decide, "make_decision_for_market", callback)
    assert await runner.scan_and_log(max_markets=2) == 0
    assert callback.await_count == 2
    assert not tracker.get_pending_signals()
