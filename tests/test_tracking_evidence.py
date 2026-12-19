"""Fictional tracking decisions must use the same held-side evidence as threshold exits."""

from datetime import datetime, timedelta, timezone
from decimal import Inexact, localcontext
from unittest.mock import AsyncMock, MagicMock

import pytest

from kalshi_toolbox.jobs import execute, track
from kalshi_toolbox.utils.database import Position
from tests.exit_fixtures import sell_response
from tests.market_fixtures import active_market, bid_book

pytestmark = pytest.mark.asyncio


def case(monkeypatch, *, when=None, row=None, side="YES"):
    db, client = AsyncMock(), AsyncMock()
    position = Position(
        id=1,
        market_id="PRIVATE-MARKER",
        side=side,
        entry_price=0.40,
        quantity=5,
        timestamp=when or datetime.now(),
        live=True,
        status="open",
        stop_loss_price=0.31,
        take_profit_price=0.55 if when else 0.45,
        max_hold_hours=1 if when else None,
    )
    db.get_open_live_positions.return_value = [position]
    db.begin_exit.return_value = (
        db.finish_exit.return_value
    ) = db.record_partial_exit.return_value = True
    row = row or active_market(position.market_id, bid="0.46", ask="0.48", yes_bid_size_fp="1.25")
    client.get_market.return_value = {"market": row}
    client._held_on_side.return_value = 5
    client.get_orders.return_value = {"orders": [], "cursor": ""}
    client.place_order.side_effect = lambda **k: sell_response(k)
    if row["status"] == "active":
        client.get_orderbook.return_value = bid_book(row)
    monkeypatch.setattr(track, "KalshiClient", lambda: client)
    return db, client


@pytest.mark.parametrize("aware", [False, True])
async def test_time_exit_keeps_the_original_depth_and_timestamp_convention(monkeypatch, aware):
    when = datetime.now(timezone.utc if aware else None) - timedelta(hours=2)
    db, client = case(monkeypatch, when=when)
    await track.run_tracking(db, live=True)
    client.get_orderbook.assert_awaited_once()
    client.place_order.assert_awaited_once()
    sent = client.place_order.await_args.kwargs
    assert sent["guarded_quote"].ticker == "PRIVATE-MARKER"
    assert (sent["yes_price"], sent["count"], sent["reduce_only"]) == (46, 1.25, True)
    assert db.finish_exit.await_args.args[-1] == "time_based"


@pytest.mark.parametrize(
    "failure", ["other", "expired", "error", "missing", "no-size", "depth", "subcent"]
)
@pytest.mark.parametrize("live", [False, True])
async def test_an_invalid_or_moved_target_never_becomes_a_sale(monkeypatch, failure, live):
    db, client = case(monkeypatch)
    envelope = client.get_market.return_value
    row = envelope["market"]
    if failure == "other":
        envelope.update(market_ticker="OTHER")
    elif failure == "expired":
        row["quote_time"] = "2000-01-01T12:00:00Z"
    elif failure == "error":
        envelope["error"] = {"code": "failure"}
    elif failure == "missing":
        del row["ticker"]
    elif failure == "no-size":
        row["yes_bid_size_fp"] = "0"
    elif failure == "depth":
        client.get_orderbook.return_value["orderbook_fp"]["yes_dollars"][0][1] = "1"
    else:
        row.update(yes_bid_dollars="0.4599", no_ask_dollars="0.5401")
    paper = MagicMock()
    monkeypatch.setattr(execute, "log_paper_exit", paper)
    await track.run_tracking(db, live=live)
    paper.assert_not_called()
    client.place_order.assert_not_awaited()
    db.begin_exit.assert_not_awaited()
    db.record_partial_exit.assert_not_awaited()
    client.close.assert_awaited_once()


async def test_changed_limit_in_the_decision_cannot_reduce_the_floor(monkeypatch):
    db, client = case(monkeypatch)
    monkeypatch.setattr(
        track, "should_exit_position", AsyncMock(return_value=(True, "take_profit", 0.45))
    )
    await track.run_tracking(db, live=True)
    client.get_orderbook.assert_awaited_once()
    client.place_order.assert_not_awaited()


async def test_tracking_logs_omit_identifiers_earnings_and_exception_bodies(monkeypatch):
    db, client = case(monkeypatch)
    log = MagicMock()
    monkeypatch.setattr(track, "get_trading_logger", lambda *_: log)
    await track.run_tracking(db)
    client.get_market.side_effect = RuntimeError("private-detail")
    await track.run_tracking(db)
    messages = str(log.method_calls)
    assert "PRIVATE-MARKER" not in messages and "private-detail" not in messages
    assert "$" not in messages and "0.46" not in messages


async def test_scalar_no_settlement_survives_low_decimal_precision_and_needs_no_book(monkeypatch):
    row = {
        "ticker": "PRIVATE-MARKER",
        "status": "finalized",
        "result": "scalar",
        "settlement_ts": (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat(),
        "settlement_value_dollars": "0.763219",
        "notional_value_dollars": "1",
    }
    db, client = case(
        monkeypatch, when=datetime.now(timezone.utc) - timedelta(hours=2), row=row, side="NO"
    )
    with localcontext() as context:
        context.prec = 2
        context.traps[Inexact] = True
        await track.run_tracking(db, live=True)
    db.record_partial_exit.assert_awaited_once()
    log = db.record_partial_exit.await_args.args[1]
    assert log.exit_price == 0.236781 and log.pnl == -0.816095
    client.get_orderbook.assert_not_awaited()
    client.place_order.assert_not_awaited()


@pytest.mark.parametrize(
    "bad",
    [
        {"notional_value": 50},
        {"settlement_value": 67},
        {"settlement_value": 66.67},
        {"settlement_value": None},
    ],
)
async def test_conflicting_settlement_keeps_inventory_open_without_a_sale(monkeypatch, bad):
    now = datetime.now(timezone.utc)
    row = {
        "ticker": "PRIVATE-MARKER",
        "status": "finalized",
        "result": "scalar",
        "settlement_ts": (now - timedelta(minutes=1)).isoformat(),
        "notional_value_dollars": "1",
        "settlement_value_dollars": "0.6667",
        **bad,
    }
    db, client = case(monkeypatch, when=now - timedelta(hours=2), row=row, side="NO")
    await track.run_tracking(db, live=True)
    db.record_partial_exit.assert_not_awaited()
    client.get_orderbook.assert_not_awaited()
    client.place_order.assert_not_awaited()


async def test_dynamic_defaults_keep_a_shorter_stored_holding_period(monkeypatch):
    db, client = case(monkeypatch, when=datetime.now(timezone.utc) - timedelta(hours=2))
    original = db.get_open_live_positions.return_value[0]
    original.stop_loss_price = original.take_profit_price = None
    defaults = {
        "stop_loss_price": 0.30,
        "take_profit_price": 0.60,
        "target_confidence_change": 0.25,
        "max_hold_hours": 72,
    }
    monkeypatch.setattr(track, "calculate_dynamic_exit_levels", AsyncMock(return_value=defaults))
    await track.run_tracking(db, live=True)
    client.place_order.assert_awaited_once()
    snapshot = db.begin_exit.await_args.args[0]
    assert snapshot == original and snapshot.max_hold_hours == 1
    assert snapshot.take_profit_price is None and snapshot.stop_loss_price is None


@pytest.mark.parametrize("duration", [-1, True, float("nan"), "1"])
async def test_invalid_holding_period_cannot_force_a_time_exit(monkeypatch, duration):
    db, client = case(monkeypatch, when=datetime.now(timezone.utc) - timedelta(hours=2))
    db.get_open_live_positions.return_value[0].max_hold_hours = duration
    await track.run_tracking(db, live=True)
    client.place_order.assert_not_awaited()
    db.begin_exit.assert_not_awaited()
