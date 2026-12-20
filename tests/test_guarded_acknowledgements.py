"""A direct receipt must agree with the exact buy or sell, even after transport."""

import json

import httpx
import pytest

from kalshi_toolbox import mcp_server as server
from tests import test_mcp_mutating as exchange

ex = exchange.ex


def reply_to(body, **patch):
    return {
        "order_id": "O-1", "client_order_id": body["client_order_id"], "ts_ms": 1000,
        "fill_count": "3.00", "remaining_count": "0.00", "average_fill_price": body["price"],
        "average_fee_paid": "0.017500", **patch,
    }


async def submit(ex, monkeypatch, tool, respond, *, side="yes"):
    real = ex.handle

    def handle(request):
        response = real(request)
        if request.method == "POST":
            return httpx.Response(201, json=respond(json.loads(request.content)))
        return response

    monkeypatch.setattr(ex, "handle", handle)
    if tool == "close":
        ex.positions["T-A"] = "3.00" if side == "yes" else "-3.00"
        result = await server.close("T-A", count=3, price=0.51, confirm=True)
    else:
        result = await server.trade("T-A", side, count=3, price=0.51, confirm=True)
    assert len(ex.posts) == 1
    record, = map(json.loads, exchange._journal_lines())
    return result, record


@pytest.mark.parametrize("tool", ["trade", "close"])
@pytest.mark.parametrize("patch", [
    {"order_id": ""}, {"order_id": None}, {"order_id": "bad/order"},
    {"client_order_id": "DIFFERENT"}, {"client_order_id": None},
    {"fill_count": "2.00"}, {"fill_count": "-3.00"}, {"fill_count": "3.01"}, {"fill_count": "3.000"},
    {"fill_count": "NaN"}, {"fill_count": True}, {"remaining_count": "1.00"},
    {"remaining_count": None}, {"remaining_count": "-1.00"}, {"fill_count_fp": "2.00"},
    {"recovered_by_client_order_id": True}, {"ts_ms": None}, {"ts_ms": True},
    {"average_fill_price": None}, {"average_fill_price": "0.00"},
    {"average_fee_paid": "oops"}, {"error": "private-message"},
])
async def test_disputed_reply_is_pending_and_never_retried(ex, monkeypatch, tool, patch):
    result, record = await submit(ex, monkeypatch, tool, lambda body: reply_to(body, **patch))
    assert not result["ok"] and result["reason"] == "outcome_unknown"
    assert record["status"] == "pending" and record["order_id"] is None
    assert result["client_order_id"] == record["client_order_id"] == ex.posts[0]["client_order_id"]
    assert "private-message" not in str((result, record))


@pytest.mark.parametrize("body", [{}, [], {"order": None}, {"order": []}, {"order": {}}])
async def test_successful_http_status_is_insufficient(ex, monkeypatch, body):
    result, record = await submit(ex, monkeypatch, "trade", lambda _: body)
    assert not result["ok"] and record["status"] == "pending"


@pytest.mark.parametrize("tool,side,average", [
    ("trade", "yes", "0.52"), ("trade", "no", "0.48"),
    ("close", "yes", "0.50"), ("close", "no", "0.50"),
])
async def test_price_impossible_for_the_selected_side(ex, monkeypatch, tool, side, average):
    out, record = await submit(ex, monkeypatch, tool,
                               lambda b: reply_to(b, average_fill_price=average), side=side)
    assert not out["ok"] and record["status"] == "pending"


@pytest.mark.parametrize("tool,side,average,received", [
    ("trade", "yes", "0.48", 0.48), ("trade", "no", "0.52", 0.48),
    ("close", "yes", "0.53", 0.53), ("close", "no", "0.47", 0.53),
])
async def test_record_actual_price_on_the_original_leg(ex, monkeypatch, tool, side, average, received):
    out, record = await submit(ex, monkeypatch, tool,
                               lambda b: reply_to(b, average_fill_price=average), side=side)
    assert out["ok"] and out["order_state"] == "filled"
    assert out["fill_count"] == 3 and out["remaining_count"] == 0
    assert record["price"] == received and record["limit_price"] == 0.51
    assert record["average_fee_paid"] == "0.017500"
    assert record["order_id"] == "O-1" and record["client_order_id"] == ex.posts[0]["client_order_id"]


@pytest.mark.parametrize("tool", ["trade", "close"])
async def test_partial_resting_order_stays_pending(ex, monkeypatch, tool):
    out, record = await submit(ex, monkeypatch, tool, lambda b: reply_to(
        b, fill_count="1.25", remaining_count="1.75"))
    assert out["ok"] and out["order_state"] == "partial_resting"
    assert (out["fill_count"], out["remaining_count"]) == (1.25, 1.75)
    assert record["status"] == "pending" and record["acknowledged_order_id"] == "O-1"
    assert record["order_id"] is None and record["count"] == 3


async def test_nested_receipt_with_a_conflicting_count_is_not_confirmed(ex, monkeypatch):
    out, record = await submit(ex, monkeypatch, "trade",
                               lambda b: {"order": reply_to(b), "fill_count": "2.00"})
    assert not out["ok"] and record["status"] == "pending"


@pytest.mark.parametrize("filled", ["0.00", "1.25"])
async def test_ioc_sell_books_only_the_final_quantity(ex, monkeypatch, filled):
    exchange._governor_state(sod_cents=100_000, peak_cents=200_000)

    def respond(body):
        assert body["reduce_only"] is True and body["time_in_force"] == "immediate_or_cancel"
        row = reply_to(body, fill_count=filled)
        if filled == "0.00":
            del row["average_fill_price"], row["average_fee_paid"]
        return row

    out, record = await submit(ex, monkeypatch, "close", respond)
    assert out["ok"] and out["remaining_count"] == 0
    if filled == "0.00":
        assert out["order_state"] == "unfilled" and record["voided"]
    else:
        assert out["order_state"] == "partial" and record["count"] == 1.25
        assert record["original_count"] == 3


@pytest.mark.parametrize("tool", ["trade", "close"])
async def test_exchange_reply_survives_a_local_journal_error(ex, monkeypatch, caplog, tool):
    from kalshi_toolbox.agent import journal_store

    def fail(*args):
        raise OSError("private-journal-path")

    monkeypatch.setattr(journal_store, "finish_order", fail)
    ex.positions["T-A"] = "3.00"
    if tool == "trade":
        out = await server.trade("T-A", "yes", 1, confirm=True)
    else:
        out = await server.close("T-A", count=1, confirm=True)
    assert not out["ok"] and not out["journaled"] and out["reason"] == "journal_failure"
    assert out["order_id"] == "O-1" and out["client_order_id"] == ex.posts[0]["client_order_id"]
    assert len(ex.posts) == 1 and "private-journal-path" not in str(out) + caplog.text
    pending, = map(json.loads, exchange._journal_lines())
    assert pending["status"] == "pending" and pending["client_order_id"] == out["client_order_id"]


async def test_a_quantity_only_update_cannot_erase_a_confirmed_fill(ex, monkeypatch):
    from kalshi_toolbox.agent.journal import reconcile_fills

    out, record = await submit(ex, monkeypatch, "trade", reply_to)
    assert out["ok"] and record["strategy"] == "unassigned"
    assert record["execution_evidence"] == "direct_v2"
    for count in ("0.00", "1.00"):
        fills = [{"order_id": record["order_id"], "count_fp": count}]
        assert reconcile_fills([record], fills, set()) == ([record], [])
