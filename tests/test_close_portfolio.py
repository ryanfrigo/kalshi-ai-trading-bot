"""Guarded closes must observe stable inventory beyond the selected market."""

import json
from unittest.mock import patch
from urllib.parse import parse_qs

import pytest

import kalshi_toolbox.mcp_server as server
from kalshi_toolbox.clients.kalshi_client import KalshiClient, KalshiOrderBlocked
from tests import test_mcp_mutating as fixtures
from tests.test_guarded_portfolio import populate, resting

ex = fixtures.ex


async def close():
    return await server.close(ticker="T-A", count=1, confirm=True)


def change(ex, what):
    if what == "increase":
        ex.positions["COMPANION"] = "1.01"
    elif what == "replace":
        ex.positions = {"T-A": ex.positions["T-A"], "ELSEWHERE": "-1.00", "COMPANION": "1.00"}
    elif what == "offset":
        ex.positions.update(COMPANION="-1.00", SIBLING="1.00")
    elif what == "event":
        ex.event_positions[0]["event_exposure_dollars"] = "0.800001"
    elif what == "working":
        ex.resting[0]["order_id"] = "changed"
    elif what == "extra":
        ex.resting.append(
            resting(order_id="extra", client_order_id="unrelated", ticker="COMPANION")
        )
    else:
        ex.resting.clear()


@pytest.mark.parametrize("side", ["3.00", "-3.00"])
@pytest.mark.parametrize(
    "what", ["increase", "replace", "offset", "event", "working", "extra", "removed"]
)
@pytest.mark.parametrize("halt", [False, True])
async def test_manual_change_beside_the_sale_stops_it_even_if_room_remains(ex, what, side, halt):
    if halt:
        fixtures._governor_state(sod_cents=100_000, peak_cents=200_000)
    populate(ex)
    ex.positions["T-A"] = side
    original = KalshiClient.place_order

    async def another_writer(self, *args, **kwargs):
        assert json.loads(fixtures._journal_lines()[0])["status"] == "pending"
        change(ex, what)
        return await original(self, *args, **kwargs)

    with (
        patch.object(KalshiClient, "place_order", another_writer),
        pytest.raises(
            KalshiOrderBlocked, match="^RISK_HALT$" if halt else "^EXIT_QUANTITY_CHANGED$"
        ),
    ):
        await close()
    assert ex.gets_only() and not ex.posts
    [line] = fixtures._journal_lines()
    row = json.loads(line)
    assert row["reduce_only_ioc"] is True and row["status"] == "rejected"
    assert not any(s in line for s in ("SIBLING", "sibling-request", "COMPANION", "OTHER"))


@pytest.mark.parametrize("what", ["replace", "offset", "increase", "event"])
async def test_change_during_side_selection_blocks_before_journaling(ex, what):
    populate(ex)
    ex.positions["T-A"] = "3.00"
    original = KalshiClient.get_positions

    async def advance(self, **kwargs):
        payload = await original(self, **kwargs)
        change(ex, what)
        return payload

    with patch.object(KalshiClient, "get_positions", advance):
        result = await close()
    assert result["reason"] == "sellable_unreadable"
    assert ex.gets_only() and not fixtures._journal_lines()


@pytest.mark.parametrize("problem", ["positions", "orders", "event"])
async def test_other_incomplete_pages_must_never_enable_a_sale(ex, problem):
    populate(ex)
    ex.positions["T-A"] = "3.00"
    if problem == "positions":
        ex.positions["COMPANION"] = "malformed"
    elif problem == "orders":
        ex.resting.append(resting(ticker="NEW"))
    else:
        ex.event_positions[0]["subaccount"] = 1
    result = await close()
    assert result["reason"] == (
        "sellable_unreadable" if problem == "orders" else "position_unreadable"
    )
    assert ex.gets_only() and not fixtures._journal_lines()


async def test_reordered_stable_account_still_reserves_only_matching_units(ex):
    populate(ex)
    ex.positions["T-A"] = "3.00"
    ex.resting.append(
        resting(
            ticker="T-A", order_id="selected", client_order_id="reserved", remaining_count_fp="1.75"
        )
    )
    original = KalshiClient.place_order

    async def shuffled(self, *args, **kwargs):
        ex.positions = dict(reversed(ex.positions.items()))
        ex.resting.reverse()
        return await original(self, *args, **kwargs)

    with patch.object(KalshiClient, "place_order", shuffled):
        result = await server.close(ticker="T-A", confirm=True)
    assert result["ok"] and len(ex.posts) == 1
    [body] = ex.posts
    assert body["count"] == "1.00" and body["reduce_only"] is True
    assert body["time_in_force"] == "immediate_or_cancel"
    assert "sibling" not in json.dumps([ex.posts, result, fixtures._journal_lines()]).lower()
    for suffix, n in (("/positions", 4), ("/orders", 3)):
        queries = [
            parse_qs(query) for m, path, query in ex.log if m == "GET" and path.endswith(suffix)
        ]
        assert len(queries) == n and all("ticker" not in query for query in queries)
