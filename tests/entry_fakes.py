"""Helpers for explicitly mocked order clients only."""
from unittest.mock import AsyncMock

from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.utils.entry_receipts import entry_receipt


def enable_fixture_mode(monkeypatch):
    """Exercise the configured path in one test with an in-memory fake."""
    monkeypatch.setattr(settings.trading, "live_trading_enabled", True)
    monkeypatch.setattr(settings.trading, "paper_trading_mode", False)


def full_reply(**request):
    cents = request["yes_price"] if request["side"] == "yes" else 100 - request["no_price"]
    return {
        "order_id": "fixture-order", "client_order_id": request["client_order_id"],
        "fill_count": f"{request['count']:.2f}", "remaining_count": "0.00",
        "ts_ms": 1700000000000, "average_fill_price": f"{cents / 100:.4f}",
        "average_fee_paid": "0.0170",
    }


def mock_recording(db):
    def finish(position, request_id, limit_cents, reply):
        return entry_receipt(reply, client_order_id=request_id, side=position.side,
                             requested=position.quantity, limit_cents=limit_cents)

    db.begin_entry = AsyncMock(return_value=True)
    db.finish_entry = AsyncMock(side_effect=finish)
    return db


def empty_market(client):
    client.get_positions = AsyncMock(return_value={"market_positions": [], "cursor": ""})
    client.get_orders = AsyncMock(return_value={"orders": [], "cursor": ""})
    return client
