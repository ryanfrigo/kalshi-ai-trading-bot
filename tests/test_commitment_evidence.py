"""A proposed price must never mark down an existing commitment."""

import httpx
import pytest

from kalshi_toolbox import mcp_server as server
from tests import test_mcp_mutating as exchange

ex = exchange.ex
HELD = {"ticker": "T-A", "position_fp": "1.00"}
RESTING = {"ticker": "T-A", "order_id": "A1", "book_side": "bid", "remaining_count_fp": "1.00"}


@pytest.mark.parametrize("kind", ["holding", "resting"])
@pytest.mark.parametrize("price", [0.01, 0.49, 0.99])
async def test_even_a_one_cent_order_sees_the_same_prior_commitment(ex, price, kind):
    if kind == "holding":
        ex.positions["T-A"] = "100.00"
    else:
        ex.resting.append({**RESTING, "remaining_count_fp": "100.00"})
    result = await server.trade("T-A", "yes", 10, price=price, confirm=True)
    assert not result["ok"] and "capped to 0" in result["reason"]
    assert not ex.posts and not exchange._journal_lines()


@pytest.mark.parametrize("side,fp,book", [("yes", "-0.01", "ask"), ("no", "0.01", "bid")])
@pytest.mark.parametrize("kind", ["holding", "resting"])
async def test_a_buy_cannot_offset_existing_opposite_activity(ex, side, fp, book, kind):
    if kind == "holding":
        ex.positions["T-A"] = fp
    else:
        ex.resting.append({**RESTING, "book_side": book, "remaining_count_fp": "0.01"})
    result = await server.trade("T-A", side, 1, confirm=True)
    assert not result["ok"] and result["reason"] == "opposite_exposure"
    assert not ex.posts and not exchange._journal_lines()


@pytest.mark.parametrize("kind,rows", [
    ("positions", [HELD, HELD]), ("positions", [{**HELD, "position": -1}]),
    ("positions", [{**HELD, "position_fp": "0.0001"}]),
    ("positions", [{**HELD, "position_fp": None, "position": 1}]),
    ("positions", [{**HELD, "ticker": "T-B"}]),
    ("positions", [{"ticker": "T-A", "position": "2"}]),
    ("orders", [RESTING, RESTING]), ("orders", [{**RESTING, "remaining_count": 0}]),
    ("orders", [{**RESTING, "remaining_count_fp": "-1.00"}]),
    ("orders", [{**RESTING, "order_id": None}]), ("orders", [{**RESTING, "status": "canceled"}]),
    ("orders", [{**RESTING, "ticker": "T-B"}]),
    ("orders", [{**RESTING, "outcome_side": "no"}]),
])
async def test_contradictions_and_unidentified_rows_do_not_create_room(ex, monkeypatch, kind, rows):
    real = ex.handle

    def handler(request):
        response = real(request)
        if request.method == "GET" and request.url.path.endswith("/" + kind):
            key = "market_positions" if kind == "positions" else kind
            return httpx.Response(200, json={key: rows, "cursor": ""})
        return response

    monkeypatch.setattr(ex, "handle", handler)
    result = await server.trade("T-A", "yes", 1, confirm=True)
    assert not result["ok"] and result["reason"] == "exposure_unreadable"
    assert not ex.posts and not exchange._journal_lines()


@pytest.mark.parametrize("kind", ["positions", "orders"])
@pytest.mark.parametrize("marker", [None, 0, False, [], " ", "cycle", "omitted", "error"])
async def test_cursor_must_reach_an_explicit_end(ex, monkeypatch, kind, marker):
    real = ex.handle
    reads = []

    def handler(request):
        response = real(request)
        if request.method == "GET" and request.url.path.endswith("/" + kind):
            reads.append(True)
            payload = response.json()
            if marker == "omitted":
                del payload["cursor"]
            elif marker == "error":
                payload["error"] = "failed"
            else:
                payload["cursor"] = marker
            return httpx.Response(200, json=payload)
        return response

    monkeypatch.setattr(ex, "handle", handler)
    result = await server.trade("T-A", "yes", 1, confirm=True)
    assert not result["ok"] and result["reason"] == "exposure_unreadable"
    assert len(reads) == (2 if marker == "cycle" else 1)
    assert not ex.posts


async def test_fractional_commitments_add_before_sizing(ex):
    ex.positions["T-A"] = "49.50"
    ex.resting.append({**RESTING, "remaining_count_fp": "49.98"})
    result = await server.trade("T-A", "yes", 500)
    # 10,000c cap minus 9,948c of prior face value leaves exactly 52c.
    assert result["count"] == 1 and result["estimated_debit_cents"] == 52
    ex.resting[0]["remaining_count_fp"] = "49.99"
    assert not (await server.trade("T-A", "yes", 1))["ok"]
    assert not ex.posts


@pytest.mark.parametrize("repeat", [False, True])
async def test_unique_order_ids_are_required_across_pages(ex, monkeypatch, repeat):
    real = ex.handle

    def handler(request):
        response = real(request)
        if request.method == "GET" and request.url.path.endswith("/orders"):
            last = "cursor" in request.url.params
            row = {**RESTING, "order_id": "A1" if repeat or not last else "A2"}
            return httpx.Response(200, json={"orders": [row], "cursor": "" if last else "next"})
        return response

    monkeypatch.setattr(ex, "handle", handler)
    result = await server.trade("T-A", "yes", 500)
    if repeat:
        assert result["reason"] == "exposure_unreadable"
    else:
        # $98 remains. The estimated cost of the next unit would cross the cap.
        assert result["count"] == 189 and result["estimated_debit_cents"] == 9781
    assert not ex.posts
