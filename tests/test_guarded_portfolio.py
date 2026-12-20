"""A second market can change while a guarded order waits for its journal slot.

All requests in this file use an in-memory exchange and a temporary journal.
"""

import json
from unittest.mock import patch
from urllib.parse import parse_qs

import pytest

import kalshi_toolbox.mcp_server as server
from kalshi_toolbox.clients.kalshi_client import KalshiClient, KalshiOrderBlocked
from kalshi_toolbox.utils.exposure import review_positions, review_resting
from kalshi_toolbox.utils.pagination import PageLimitReached
from tests import test_mcp_mutating as fixtures

ex = fixtures.ex


def resting(**changes):
    return dict(
        dict(
            order_id="sibling-order",
            client_order_id="sibling-request",
            ticker="SIBLING",
            book_side="ask",
            remaining_count_fp="1.00",
            no_price_dollars="0.46",
            status="resting",
        ),
        **changes,
    )


def populate(ex):
    ex.positions = {"SIBLING": "-1.00", "COMPANION": "1.00"}
    ex.resting = [resting()]
    ex.event_positions = [{"event_ticker": "OTHER", "event_exposure_dollars": "0.80"}]


async def ask():
    return await server.trade(ticker="T-A", side="yes", count=1, confirm=True)


async def expect_hold(ex):
    with pytest.raises(KalshiOrderBlocked, match="^ENTRY_EXPOSURE_CHANGED$"):
        await ask()
    assert ex.gets_only() and not ex.posts
    [line] = fixtures._journal_lines()
    assert json.loads(line)["status"] == "rejected"
    assert not any(
        s in line for s in ("SIBLING", "COMPANION", "sibling-request", "sibling-order", "OTHER")
    )
    assert not any("historical" in path for _, path, _ in ex.log)


@pytest.mark.parametrize(
    "change",
    [
        "new_position",
        "closed",
        "offsetting",
        "flip",
        "new_order",
        "removed",
        "size",
        "replace",
        "request",
        "price",
        "event",
        "new_event",
        "order_scope",
        "unidentified",
        "missing_direction",
    ],
)
async def test_equal_balance_cannot_hide_manual_activity_after_reserving(ex, change):
    populate(ex)
    original = KalshiClient.place_order

    async def competing(self, *args, **kwargs):
        assert json.loads(fixtures._journal_lines()[0])["status"] == "pending"
        if change == "new_position":
            ex.positions["ELSEWHERE"] = "0.01"
        elif change == "closed":
            ex.positions.pop("SIBLING")
        elif change == "offsetting":
            ex.positions.update(SIBLING="1.00", COMPANION="-1.00")
        elif change == "flip":
            ex.positions["SIBLING"] = "1.00"
        elif change == "new_order":
            ex.resting.append(resting(order_id="other", client_order_id="other-request"))
        elif change == "removed":
            ex.resting.clear()
        elif change == "size":
            ex.resting[0]["remaining_count_fp"] = "0.99"
        elif change == "replace":
            ex.resting[0]["order_id"] = "replacement"
        elif change == "request":
            ex.resting[0]["client_order_id"] = "replacement"
        elif change == "price":
            ex.resting[0]["no_price_dollars"] = "0.4601"
        elif change == "event":
            ex.event_positions[0]["event_exposure_dollars"] = "0.800001"
        elif change == "new_event":
            ex.event_positions.append({"event_ticker": "NEW", "event_exposure_dollars": "0"})
        elif change == "order_scope":
            ex.resting[0]["exchange_index"] = 2
        elif change == "unidentified":
            del ex.resting[0]["order_id"]
        else:
            del ex.resting[0]["book_side"]
        return await original(self, *args, **kwargs)

    with patch.object(KalshiClient, "place_order", competing):
        await expect_hold(ex)


@pytest.mark.parametrize(
    "bad",
    [
        "duplicate_order",
        "duplicate_request",
        "error",
        "unknown_market",
        "wrong_scope",
        "bad_direction",
        "bad_count",
        "duplicate_event",
        "scope_event",
        "invalid_order",
        "failed_event",
    ],
)
async def test_unusable_evidence_elsewhere_blocks_before_journaling(ex, bad):
    populate(ex)
    if bad == "duplicate_order":
        ex.resting.append(resting(ticker="COMPANION", client_order_id="different"))
    elif bad == "duplicate_request":
        ex.resting.append(resting(ticker="COMPANION", order_id="different"))
    elif bad == "error":
        ex.resting[0]["success"] = False
    elif bad == "unknown_market":
        del ex.resting[0]["ticker"]
    elif bad == "wrong_scope":
        ex.resting[0]["subaccount"] = 2
    elif bad == "bad_direction":
        ex.resting[0]["outcome_side"] = "yes"
    elif bad == "bad_count":
        ex.positions["SIBLING"] = "1.234"
    elif bad == "duplicate_event":
        ex.event_positions *= 2
    elif bad == "scope_event":
        ex.event_positions[0]["exchange_index"] = 1
    elif bad == "failed_event":
        ex.event_positions[0]["error"] = {"message": "private explanation"}
    else:
        ex.resting[0]["order_id"] = None
    result = await ask()
    assert result["reason"] == "exposure_unreadable"
    assert ex.gets_only() and not fixtures._journal_lines()


@pytest.mark.parametrize("order_id", ["coid:local", "other/page", "..", "x" * 129])
async def test_a_working_order_in_another_market_must_be_traceable(ex, order_id):
    populate(ex)
    ex.resting[0]["order_id"] = order_id
    assert (await ask())["reason"] == "exposure_unreadable"
    assert ex.gets_only() and not fixtures._journal_lines()


async def test_reordering_unrelated_rows_does_not_resize_the_selected_market(ex):
    populate(ex)
    ex.resting.append(resting(ticker="COMPANION", order_id="next", client_order_id="second"))
    ex.event_positions.append({"event_ticker": "SECOND", "event_exposure_dollars": "0.20"})
    original = KalshiClient.place_order

    async def reorder(self, *args, **kwargs):
        ex.resting.reverse()
        ex.positions = dict(reversed(ex.positions.items()))
        ex.event_positions.reverse()
        return await original(self, *args, **kwargs)

    with patch.object(KalshiClient, "place_order", reorder):
        assert (await ask())["ok"]
    assert len(ex.posts) == 1 and ex.posts[0]["count"] == "1.00"
    for suffix in ("/positions", "/orders"):
        queries = [
            parse_qs(query)
            for method, path, query in ex.log
            if method == "GET" and path.endswith(suffix)
        ]
        assert len(queries) == 3 and all("ticker" not in query for query in queries)
    assert "sibling" not in json.dumps(ex.posts).lower()
    assert "sibling" not in fixtures._journal_lines()[0].lower()


@pytest.mark.parametrize("field", ["balance", "portfolio_value"])
async def test_subcent_changes_must_be_seen_even_when_the_whole_cent_cap_is_unchanged(ex, field):
    populate(ex)
    original = KalshiClient.get_balance

    async def balance(self):
        reply = await original(self)
        changed = bool(fixtures._journal_lines())
        whole = reply[field] // 100
        reply[field + "_dollars"] = str(whole) + (".000002" if changed else ".000001")
        return reply

    with patch.object(KalshiClient, "get_balance", balance):
        await expect_hold(ex)


@pytest.mark.parametrize(
    "problem",
    [
        "scope",
        "repeated",
        "count",
        "currency",
        "name",
        "cursor",
        "event_missing",
        "event_repeated",
        "event_value",
        "event_units",
        "event_object",
        "failure",
    ],
)
@pytest.mark.parametrize("phase", ["before", "after"])
async def test_last_position_page_is_checked_on_both_reads(ex, problem, phase):
    populate(ex)
    seen = []

    async def positions(self, *, ticker, cursor=None):
        assert ticker is None
        final = bool(fixtures._journal_lines())
        seen.append((final, cursor))
        if cursor is None:
            return {
                "cursor": "next",
                "market_positions": [{"ticker": "SIBLING", "position_fp": "0.25"}],
                "event_positions": [{"event_ticker": "FIRST", "event_exposure_dollars": "0.12"}],
            }
        assert cursor == "next"
        row = {"ticker": "END", "position_fp": "0.10"}
        event = {"event_ticker": "LAST", "event_exposure_dollars": "0.01"}
        response = {"cursor": "", "market_positions": [row], "event_positions": [event]}
        if final == (phase == "after"):
            if problem == "scope":
                row["exchange_index"] = 1
            elif problem == "repeated":
                row["ticker"] = "SIBLING"
            elif problem == "count":
                row["position"] = 1
            elif problem == "currency":
                row["market_exposure_dollars"] = "0.11"
            elif problem == "name":
                row["market_ticker"] = "unknown"
            elif problem == "cursor":
                del response["cursor"]
            elif problem == "event_missing":
                del response["event_positions"]
            elif problem == "event_repeated":
                event["event_ticker"] = "FIRST"
            elif problem == "event_value":
                event["event_exposure_dollars"] = "-1"
            elif problem == "event_units":
                event["event_exposure"] = 2
            elif problem == "event_object":
                response["event_positions"] = {}
            else:
                row["success"] = False
        return response

    with patch.object(KalshiClient, "get_positions", positions):
        if phase == "before":
            assert (await ask())["reason"] == "exposure_unreadable"
            assert not fixtures._journal_lines() and ex.gets_only()
        else:
            await expect_hold(ex)
    assert seen[-1] == (phase == "after", "next")


@pytest.mark.parametrize("kind", ["market", "event", "order"])
async def test_reusing_mutable_page_buffers_never_rewrites_the_first_read(kind):
    class Pages:
        def __init__(self):
            self.first = (
                {"ticker": "T-A", "position_fp": "1.00"}
                if kind == "market"
                else (
                    {"event_ticker": "ACTIVITY", "event_exposure_dollars": "0.11"}
                    if kind == "event"
                    else resting(ticker="T-A")
                )
            )

        async def get_positions(self, cursor=None, **params):
            if not cursor:
                return {
                    "market_positions": [self.first] if kind == "market" else [],
                    "event_positions": [self.first] if kind == "event" else [],
                    "cursor": "next",
                }
            self.first["note"] = "changed"
            return {"market_positions": [], "event_positions": [], "cursor": ""}

        async def get_orders(self, cursor=None, **params):
            if not cursor:
                return {"orders": [self.first], "cursor": "next"}
            self.first["note"] = "changed"
            return {"orders": [], "cursor": ""}

    client = Pages()
    read = review_resting if kind == "order" else review_positions
    first, before = await read(client, "T-A")
    assert "changed" not in str(first)
    _, after = await read(client, "T-A")
    assert before != after and isinstance(before, bytes)
    with pytest.raises(PageLimitReached):
        await read(client, "T-A", max_pages=1)
