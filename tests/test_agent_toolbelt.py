"""Tests for the agent toolbelt order-sizing guard.

cap_count caps an intended contract count so the order never exceeds the
per-position equity cap or available cash — a hard backstop independent of
whatever size the agent (or strategy) asks for.
"""
import asyncio
import json

import pytest

from kalshi_toolbox.agent.toolbelt import (
    _normalize_ticker, cap_count, close_position, place_guarded_order,
)
from tests.market_fixtures import active_market


def test_cap_count_allows_within_limits():
    # equity 80000c -> 10% cap 8000c; price 95c -> up to 84 contracts; cash ample.
    n, reason = cap_count(16, price_cents=95, equity_cents=80000, cash_cents=60000)
    assert n == 16
    assert reason == ""


def test_cap_count_caps_to_position_pct():
    n, reason = cap_count(1000, price_cents=95, equity_cents=80000, cash_cents=60000)
    assert n == 84  # floor(8000 / 95)
    assert "position cap" in reason.lower()


def test_cap_count_caps_to_cash():
    n, reason = cap_count(1000, price_cents=95, equity_cents=80000, cash_cents=1000)
    assert n == 10  # floor(1000 / 95)
    assert "cash" in reason.lower()


def test_cap_count_zero_when_insufficient_cash():
    n, reason = cap_count(16, price_cents=95, equity_cents=80000, cash_cents=50)
    assert n == 0


def test_cap_count_custom_position_pct():
    # 5% of 80000 = 4000c -> floor(4000/95)=42
    n, reason = cap_count(1000, price_cents=95, equity_cents=80000,
                          cash_cents=60000, max_position_pct=0.05)
    assert n == 42


# ---------------------------------------------------------------------------
# Edge Policy gate — place_guarded_order consults the active policy
# ---------------------------------------------------------------------------


class _Decision:
    halted = False
    current_equity_cents = 80000
    def to_dict(self):
        return {"halted": False}


class _Governor:
    async def check(self):
        return _Decision()


class _ReachedMarket(Exception):
    """Sentinel: proves execution got PAST the policy gate to the market call."""


class _NoMarketClient:
    async def get_market(self, ticker):
        raise _ReachedMarket(ticker)


def _write_policy(tmp_path, blocks):
    p = tmp_path / "edge_policy.json"
    p.write_text(json.dumps({"meta": {}, "blocks": blocks,
                             "warnings": [], "haircuts": []}))
    return str(p)


def test_policy_blocks_a_trade_in_a_blocked_category(tmp_path):
    # Policy blocks the KXCPI series; a KXCPI trade must be refused BEFORE any
    # market call (the fake client would raise if reached).
    policy_path = _write_policy(tmp_path, [
        {"dimension": "category", "label": "KXCPI", "reason": "loses", "n": 6, "pnl": -66.0}])
    res = asyncio.run(place_guarded_order(
        _NoMarketClient(), ticker="KXCPI-26JUN-3", side="no", count=10,
        price=0.95, est_prob=0.97, governor=_Governor(), dry=True,
        policy_path=policy_path))
    assert res["ok"] is False
    assert res["reason"] == "blocked_by_policy"
    assert res["policy_verdict"]["verdict"] == "BLOCK"


def test_override_policy_bypasses_the_block(tmp_path):
    # With override, the gate is skipped and execution proceeds to the market
    # (proven by the sentinel the fake client raises).
    policy_path = _write_policy(tmp_path, [
        {"dimension": "category", "label": "KXCPI", "reason": "loses", "n": 6, "pnl": -66.0}])
    with pytest.raises(_ReachedMarket):
        asyncio.run(place_guarded_order(
            _NoMarketClient(), ticker="KXCPI-26JUN-3", side="no", count=10,
            price=0.95, est_prob=0.97, governor=_Governor(), dry=True,
            policy_path=policy_path, override_policy=True))


def test_no_policy_file_allows_trade_through_to_market(tmp_path):
    # Backward-compatible: no saved policy -> no gate -> proceeds to the market.
    missing = str(tmp_path / "does_not_exist.json")
    with pytest.raises(_ReachedMarket):
        asyncio.run(place_guarded_order(
            _NoMarketClient(), ticker="KXCPI-26JUN-3", side="no", count=10,
            price=0.95, est_prob=0.97, governor=_Governor(), dry=True,
            policy_path=missing))


# ---------------------------------------------------------------------------
# H1: a HAIRCUT that erases edge must abort (not silently place a -EV order)
# ---------------------------------------------------------------------------

class _MarketClient:
    """Minimal happy-path fake: tradeable market + ample cash, dry-run friendly."""
    def __init__(self, no_ask=0.95, yes_ask=0.10, cash=100000):
        self._no_ask, self._yes_ask, self._cash = no_ask, yes_ask, cash
        self.placed = []
    async def get_market(self, ticker):
        bid = 1 - self._no_ask
        return {"market": active_market(ticker, bid=f"{bid:.4f}", ask=f"{self._yes_ask:.4f}")}
    async def get_balance(self):
        return {"balance": self._cash, "portfolio_value": 0}
    async def get_positions(self, ticker=None):
        return {"cursor": "", "market_positions": []}
    async def get_orders(self, ticker=None, status=None):
        return {"cursor": "", "orders": []}
    async def place_order(self, **kw):
        self.placed.append(kw)
        return {"order": {"order_id": "oid", "fill_count": kw.get("count")}}


def _write_policy_full(tmp_path, blocks=None, warnings=None, haircuts=None):
    p = tmp_path / "edge_policy.json"
    p.write_text(json.dumps({"meta": {}, "blocks": blocks or [],
                             "warnings": warnings or [], "haircuts": haircuts or []}))
    return str(p)


_HAIRCUT_9599 = {"band": "[0.95,0.99]", "lo": 0.95, "hi": 0.99,
                 "shrink_to": 0.72, "n": 8, "gap": 0.25}


def test_haircut_that_erases_edge_aborts(tmp_path):
    # est_prob 0.97 shrinks to 0.72; NO ask is 0.95 -> edge 0.72-0.95 < 0 -> abort.
    policy_path = _write_policy_full(tmp_path, haircuts=[_HAIRCUT_9599])
    client = _MarketClient(no_ask=0.95)
    res = asyncio.run(place_guarded_order(
        client, ticker="KXX-1", side="no", count=10, price=None, est_prob=0.97,
        governor=_Governor(), dry=True, policy_path=policy_path))
    assert res["ok"] is False
    assert res["reason"] == "haircut_erased_edge"
    assert client.placed == []  # nothing placed


def test_haircut_that_preserves_edge_proceeds(tmp_path):
    # est_prob 0.97 shrinks to 0.72; buy at 0.60 -> edge 0.72-0.60 > 0 -> proceeds.
    policy_path = _write_policy_full(tmp_path, haircuts=[_HAIRCUT_9599])
    client = _MarketClient(no_ask=0.95)
    res = asyncio.run(place_guarded_order(
        client, ticker="KXX-1", side="no", count=10, price=0.60, est_prob=0.97,
        governor=_Governor(), dry=True, policy_path=policy_path))
    assert res["ok"] is True
    assert res["policy_note"]["est_prob_shrunk_to"] == 0.72
    assert res["edge"] == round(0.72 - 0.60, 4)


def test_override_lets_an_edge_erasing_haircut_through(tmp_path):
    policy_path = _write_policy_full(tmp_path, haircuts=[_HAIRCUT_9599])
    client = _MarketClient(no_ask=0.95)
    res = asyncio.run(place_guarded_order(
        client, ticker="KXX-1", side="no", count=10, price=None, est_prob=0.97,
        governor=_Governor(), dry=True, policy_path=policy_path, override_policy=True))
    assert res["ok"] is True
    assert res["edge"] < 0  # -EV, but the agent explicitly overrode


def test_resting_order_expiry_is_passed_to_the_exchange(tmp_path):
    # Resting-bid nets must expire so stale quotes can't be picked off.
    client = _MarketClient(no_ask=0.95)
    res = asyncio.run(place_guarded_order(
        client, ticker="KXX-1", side="no", count=2, price=0.88, est_prob=0.95,
        governor=_Governor(), dry=False, journal_path=str(tmp_path / "j.jsonl"),
        policy_path=str(tmp_path / "none.json"), expiration_ts=1790500000))
    assert res["ok"] is True
    assert client.placed[0]["expiration_ts"] == 1790500000


def test_no_expiry_by_default(tmp_path):
    client = _MarketClient(no_ask=0.95)
    asyncio.run(place_guarded_order(
        client, ticker="KXX-1", side="no", count=2, price=0.88, est_prob=0.95,
        governor=_Governor(), dry=False, journal_path=str(tmp_path / "j.jsonl"),
        policy_path=str(tmp_path / "none.json")))
    assert "expiration_ts" not in client.placed[0]


# ---------------------------------------------------------------------------
# Aggregate exposure: held + resting on a ticker must be read fail-closed
# ---------------------------------------------------------------------------

class _ExposureClient(_MarketClient):
    """Fake whose position/order pages are scripted per cursor (None = first page)."""
    def __init__(self, positions=None, orders=None, **kw):
        super().__init__(**kw)
        self._positions = positions if positions is not None else {None: {"cursor": "", "market_positions": []}}
        self._orders = orders if orders is not None else {None: {"cursor": "", "orders": []}}
        self.position_cursors, self.order_cursors = [], []
    async def get_positions(self, ticker=None, cursor=None, **kw):
        self.position_cursors.append(cursor)
        return self._positions[cursor]
    async def get_orders(self, ticker=None, status=None, cursor=None, **kw):
        self.order_cursors.append(cursor)
        return self._orders[cursor]


def _buy(client, tmp_path, side="no"):
    # $800 equity -> 10% cap = 8000c; at 90c one ticker may hold at most 88 contracts.
    return asyncio.run(place_guarded_order(
        client, ticker="KXT", side=side, count=88, price=0.90, est_prob=0.99,
        governor=_Governor(), dry=True, journal_path=str(tmp_path / "j.jsonl"),
        policy_path=str(tmp_path / "none.json")))


def test_legacy_position_field_counts_as_held(tmp_path):
    client = _ExposureClient(positions={None: {"cursor": "", "market_positions": [
        {"ticker": "KXT", "position": -88}]}})
    res = _buy(client, tmp_path)
    assert res["ok"] is False
    assert "capped to 0" in res["reason"]


@pytest.mark.parametrize("route", ["cli", "python"])
@pytest.mark.parametrize("dry", [True, False])
def test_opposite_commitment_on_a_later_page_blocks_entry_before_intent(tmp_path, route, dry):
    client = _ExposureClient(orders={
        None: {"cursor": "more", "orders": []},
        "more": {"cursor": "", "orders": [
            {"ticker": "KXT", "remaining_count_fp": "0.01", "order_id": "working",
             "outcome_side": "yes", "yes_price_dollars": "0.51"}]},
    })
    journal = tmp_path / "j.jsonl"
    result = asyncio.run(place_guarded_order(
        client, ticker="KXT", side="no", count=1, price=0.90, governor=_Governor(),
        dry=dry, submission_route=route, journal_path=str(journal),
        policy_path=str(tmp_path / "none.json")))
    assert result == {"ok": False, "reason": "opposite_exposure"}
    assert client.order_cursors == [None, "more"] and not client.placed and not journal.exists()


def test_legacy_preview_does_not_lose_the_sign_of_a_holding(tmp_path):
    client = _ExposureClient(positions={None: {"cursor": "", "market_positions": [
        {"ticker": "KXT", "position": 1}]}})
    assert _buy(client, tmp_path) == {"ok": False, "reason": "opposite_exposure"}


def test_legacy_remaining_count_counts_as_resting(tmp_path):
    client = _ExposureClient(orders={None: {"cursor": "", "orders": [
        {"ticker": "KXT", "remaining_count": 88}]}})
    res = _buy(client, tmp_path)
    assert res["ok"] is False
    assert "capped to 0" in res["reason"]


def test_v2_fp_fields_still_count(tmp_path):
    client = _ExposureClient(
        positions={None: {"cursor": "", "market_positions": [{"ticker": "KXT", "position_fp": "-44.00"}]}},
        orders={None: {"cursor": "", "orders": [{"ticker": "KXT", "remaining_count_fp": "44.00"}]}})
    assert _buy(client, tmp_path)["ok"] is False


def test_matching_row_without_any_count_field_fails_closed(tmp_path):
    client = _ExposureClient(positions={None: {"cursor": "", "market_positions": [{"ticker": "KXT"}]}})
    res = _buy(client, tmp_path)
    assert res["ok"] is False and res["reason"].startswith("exposure_unreadable")


def test_unparseable_count_fails_closed(tmp_path):
    client = _ExposureClient(orders={None: {"cursor": "", "orders": [
        {"ticker": "KXT", "remaining_count_fp": "lots"}]}})
    res = _buy(client, tmp_path)
    assert res["ok"] is False and res["reason"].startswith("exposure_unreadable")


@pytest.mark.parametrize("bad", [{}, {"cursor": "", "market_positions": None}, {"cursor": "", "market_positions": {}}])
def test_missing_or_odd_positions_list_fails_closed(tmp_path, bad):
    res = _buy(_ExposureClient(positions={None: bad}), tmp_path)
    assert res["ok"] is False and res["reason"].startswith("exposure_unreadable")


@pytest.mark.parametrize("bad", [{}, {"cursor": "", "orders": None}, {"cursor": "", "orders": "x"}])
def test_missing_or_odd_orders_list_fails_closed(tmp_path, bad):
    res = _buy(_ExposureClient(orders={None: bad}), tmp_path)
    assert res["ok"] is False and res["reason"].startswith("exposure_unreadable")


def test_second_page_of_positions_is_consumed(tmp_path):
    client = _ExposureClient(positions={
        None: {"market_positions": [{"ticker": "OTHER", "position_fp": "5"}], "cursor": "p2"},
        "p2": {"market_positions": [{"ticker": "KXT", "position_fp": "-88"}], "cursor": ""},
    })
    res = _buy(client, tmp_path)
    assert client.position_cursors == [None, "p2"]
    assert res["ok"] is False and "capped to 0" in res["reason"]


def test_second_page_of_orders_is_consumed(tmp_path):
    client = _ExposureClient(orders={
        None: {"orders": [], "cursor": "o2"},
        "o2": {"cursor": "", "orders": [{"ticker": "KXT", "remaining_count_fp": "88"}]},
    })
    res = _buy(client, tmp_path)
    assert client.order_cursors == [None, "o2"]
    assert res["ok"] is False and "capped to 0" in res["reason"]


def test_endless_cursor_fails_closed(tmp_path):
    class Loop(_ExposureClient):
        async def get_positions(self, ticker=None, cursor=None, **kw):
            return {"market_positions": [], "cursor": "again"}
    res = _buy(Loop(), tmp_path)
    assert res["ok"] is False and res["reason"].startswith("exposure_unreadable")


def test_empty_exposure_still_allows_the_buy(tmp_path):
    res = _buy(_ExposureClient(), tmp_path)
    assert res["ok"] is True and res["count"] == 88


@pytest.mark.parametrize("cost, expected", [("79.20", 0), ("78.21", 1), ("70.00", 8)])
def test_guard_never_discounts_held_cost_to_the_new_quote(tmp_path, cost, expected):
    client = _ExposureClient(positions={None: {"cursor": "", "market_positions": [
        {"ticker": "KXT", "position_fp": "-80", "market_exposure_dollars": cost}]}})
    result = _buy(client, tmp_path)
    assert result.get("count", 0) == expected
    if not expected:
        assert not result["ok"] and "capped to 0" in result["reason"]


@pytest.mark.parametrize("extra", [
    {"market_exposure_dollars": "bad"}, {"market_exposure_dollars": "81"},
    {"market_exposure_dollars": "-1.00"}, {"market_exposure_dollars": True},
])
def test_broken_cost_basis_is_not_guessed(tmp_path, extra):
    client = _ExposureClient(positions={None: {"cursor": "", "market_positions": [
        {"ticker": "KXT", "position_fp": "80", **extra}]}})
    assert _buy(client, tmp_path)["reason"].startswith("exposure_unreadable")


@pytest.mark.parametrize("fields", [{"book_side": "ask", "no_price_dollars": "0.99"},
                                     {"outcome_side": "yes", "yes_price_dollars": "0.99"}, {}])
def test_resting_commitment_uses_its_limit_or_face_value(tmp_path, fields):
    client = _ExposureClient(orders={None: {"cursor": "", "orders": [
        {"ticker": "KXT", "remaining_count_fp": "80", **fields}]}})
    assert "capped to 0" in _buy(client, tmp_path, side=fields.get("outcome_side", "no"))["reason"]


def test_falsey_invalid_cursor_blocks_order(tmp_path):
    client = _ExposureClient(orders={None: {"orders": [], "cursor": 0}})
    assert _buy(client, tmp_path)["reason"].startswith("exposure_unreadable")


@pytest.mark.parametrize("kind,row", [
    ("positions", {"ticker": "KXT", "position_fp": "nan"}),
    ("positions", {"ticker": "KXT", "position_fp": "inf"}),
    ("positions", {"ticker": "KXT", "position_fp": None, "position": 0}),
    ("positions", {"ticker": "KXT", "position_fp": "0.001"}),
    ("orders", {"ticker": "KXT", "remaining_count_fp": "nan"}),
    ("orders", {"ticker": "KXT", "remaining_count_fp": "-0.50"}),
    ("orders", {"ticker": "KXT", "remaining_count_fp": "", "remaining_count": 0}),
])
def test_malformed_count_fails_closed(tmp_path, kind, row):
    if kind == "positions":
        client = _ExposureClient(positions={None: {"cursor": "", "market_positions": [row]}})
    else:
        client = _ExposureClient(orders={None: {"cursor": "", "orders": [row]}})
    res = _buy(client, tmp_path)
    assert res["ok"] is False and "exposure_unreadable" in res["reason"]


@pytest.mark.parametrize("kind,resp", [
    ("positions", {"cursor": "", "market_positions": [None]}),
    ("positions", {"cursor": "", "market_positions": ["KXT"]}),
    ("positions", {"cursor": "", "market_positions": [{"position_fp": "-88"}]}),
    ("positions", {"cursor": "", "market_positions": [{"ticker": "", "position_fp": "-88"}]}),
    ("orders", {"cursor": "", "orders": [None]}),
    ("orders", {"cursor": "", "orders": [{"remaining_count_fp": "88"}]}),
])
def test_malformed_row_fails_closed(tmp_path, kind, resp):
    # A row we cannot attribute to a ticker must not count as zero exposure.
    client = (_ExposureClient(positions={None: resp}) if kind == "positions"
              else _ExposureClient(orders={None: resp}))
    res = _buy(client, tmp_path)
    assert res["ok"] is False and res["reason"].startswith("exposure_unreadable")


def test_malformed_row_on_second_positions_page_fails_closed(tmp_path):
    client = _ExposureClient(positions={
        None: {"market_positions": [{"ticker": "OTHER", "position_fp": "5"}], "cursor": "p2"},
        "p2": {"cursor": "", "market_positions": [None]},
    })
    res = _buy(client, tmp_path)
    assert client.position_cursors == [None, "p2"]
    assert res["ok"] is False and res["reason"].startswith("exposure_unreadable")


def test_well_formed_row_for_another_ticker_is_ignored(tmp_path):
    client = _ExposureClient(positions={None: {"cursor": "", "market_positions": [
        {"ticker": "OTHER", "position_fp": "5"}]}})
    res = _buy(client, tmp_path)
    assert res["ok"] is True and res["count"] == 88


def test_conflicting_position_counts_cannot_open_room_under_the_cap(tmp_path):
    # A discrepancy between one and 88 contracts must never free up capacity.
    client = _ExposureClient(positions={None: {"cursor": "", "market_positions": [
        {"ticker": "KXT", "position_fp": "-1.00", "position": -88}]}})
    res = _buy(client, tmp_path)
    assert res["ok"] is False and res["reason"] == "exposure_unreadable"


# ---------------------------------------------------------------------------
# Acknowledgements and interrupted submissions. Exchange recovery is verified separately.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dry", [None, 0, "", "false", "true"])
async def test_invalid_preview_flag_cannot_select_order_submission(dry):
    # No client is present. Any attempt to use it would fail the test.
    assert not (await place_guarded_order(None, "KXT", "yes", 1, dry=dry))["ok"]
    assert not (await close_position(None, "KXT", dry=dry))["ok"]


def test_limit_units_cannot_expand_the_cap_or_reduce_committed_cost():
    assert cap_count(100, 1, 100, 100, max_position_pct=0.29)[0] == 29
    assert cap_count(100, 1, 100, 100, committed_cents=-5)[0] == 0
    assert cap_count(100, 1, 100, 100, max_position_pct=5)[0] == 0


class _FillClient(_MarketClient):
    def __init__(self, order, *, held="5.00"):
        super().__init__(no_ask=0.60, yes_ask=0.42)
        self.order = order
        self.held = held
    async def get_positions(self, ticker=None):
        rows = [{"ticker": "KXX-1", "position_fp": self.held}] if ticker in (None, "KXX-1") else []
        return {"cursor": "", "market_positions": rows}
    async def _held_on_side(self, ticker, side):
        return max(0.0, float(self.held) * (1 if side == "yes" else -1))
    async def place_order(self, **kw):
        self.placed.append(kw)
        flags = {"reduce_only_ioc": True} if kw.get("reduce_only") is True else {}
        return {"order": self.order, **flags, **self.order}


@pytest.mark.parametrize("order,expected", [
    ({"order_id": "oid", "fill_count_fp": "3.00"}, 3.0),
    ({"order_id": "oid", "fill_count_fp": "2.50", "fill_count": "2.50"}, 2.5),
    ({"order_id": "oid", "fill_count": 4}, 4.0),
    ({"order_id": "oid"}, None),
])
def test_fill_count_reads_consistent_fp_and_legacy(tmp_path, order, expected):
    journal = str(tmp_path / "j.jsonl")
    buy = asyncio.run(place_guarded_order(
        _FillClient(order, held="0.00"), ticker="KXX-1", side="no", count=5, price=0.60, est_prob=0.80,
        governor=_Governor(), dry=False, journal_path=journal,
        policy_path=str(tmp_path / "none.json")))
    sell = asyncio.run(close_position(_FillClient({**order, "order_id": "sale"}), ticker="KXX-1", dry=False,
                                      journal_path=journal))
    assert buy["ok"] is True and buy["order_id"] == "oid" and buy["fill_count"] == expected
    assert sell["ok"] is True and sell["order_id"] == "sale" and sell["fill_count"] == expected
    records = [json.loads(line) for line in (tmp_path / "j.jsonl").read_text().splitlines()]
    assert [r["submission_route"] for r in records] == ["python", "python"]
    assert all(r["strategy"] == "unspecified" for r in records)


class _UnknownClient(_FillClient):
    async def place_order(self, **kw):
        from kalshi_toolbox.clients.kalshi_client import KalshiOrderOutcomeUnknown
        self.placed.append(kw)
        raise KalshiOrderOutcomeUnknown("outcome unknown; not resent")


@pytest.mark.parametrize("client_class, order", [
    (_UnknownClient, {}), (_FillClient, {}), (_FillClient, {"order_id": None}),
    (_FillClient, {"order_id": " "}), (_FillClient, {"order_id": True}),
    (_FillClient, {"order_id": "oid", "client_order_id": "mismatch"}),
    (_FillClient, {"order_id": "oid", "ticker": "MISMATCH"}),
    (_FillClient, {"order_id": "oid", "exchange_index": 1}),
    (_FillClient, {"order_id": "not valid"}),
    (_FillClient, {"order_id": "oid", "fill_count_fp": "3.00", "recovered_by_client_order_id": True}),
    (_FillClient, {"order_id": "oid", "fill_count_fp": "junk"}),
    (_FillClient, {"order_id": "oid", "fill_count_fp": "-1"}),
    (_FillClient, {"order_id": "oid", "fill_count_fp": "5.01"}),
    (_FillClient, {"order_id": "oid", "fill_count_fp": None, "fill_count": 4}),
    (_FillClient, {"order_id": "oid", "fill_count_fp": "2.50", "fill_count": 9}),
    (_FillClient, {"order_id": "oid", "side": "bid"}),
    (_FillClient, {"order_id": "oid", "price": "0.0001"}),
    (_FillClient, {"order_id": "oid", "fill_count": 1, "average_fill_price": "0.0001"}),
    (_FillClient, {"order_id": "oid", "fill_count": "2.01", "remaining_count": "3.00"}),
    (_FillClient, {"order_id": "oid", "fill_count": "2.01", "remaining_count": "-1"}),
    (_FillClient, {"order_id": "oid", "initial_count_fp": "4.00"}),
    (_FillClient, {"order_id": "oid", "outcome_side": "yes", "book_side": "bid"}),
])
def test_outcome_unknown_is_reported_not_raised(tmp_path, client_class, order):
    journal = tmp_path / "j.jsonl"
    buyer, seller = client_class(order, held="0.00"), client_class(order)
    buy = asyncio.run(place_guarded_order(
        buyer, ticker="KXX-1", side="no", count=5, price=0.60, est_prob=0.80,
        governor=_Governor(), dry=False, journal_path=str(journal),
        policy_path=str(tmp_path / "none.json")))
    sell = asyncio.run(close_position(seller, ticker="KXX-1", dry=False,
                                      journal_path=str(tmp_path / "sell.jsonl")))
    for res, client in ((buy, buyer), (sell, seller)):
        assert res["ok"] is False and res["reason"] == "outcome_unknown"
        assert len(client.placed) == 1  # sent once, never resent
        assert res["client_order_id"] == client.placed[0]["client_order_id"]
    assert sell["action"] == "sell"
    # journaled as pending, so the order is never invisible to the record
    recs = [json.loads(p.read_text()) for p in (journal, tmp_path / "sell.jsonl")]
    assert len(recs) == 2
    for rec, res, action in zip(recs, (buy, sell), ("buy", "sell")):
        assert rec["status"] == "pending" and rec["order_outcome"] == "outcome_unknown"
        assert rec["submission_route"] == "python" and rec["strategy"] == "unspecified"
        assert rec["client_order_id"] == res["client_order_id"]
        assert rec["action"] == action and rec["ticker"] == "KXX-1"
        assert rec["order_id"] is None and rec["outcome"] is None
    assert recs[0]["count"] == 5 and recs[0]["price"] == 0.60 and recs[0]["est_prob"] == 0.80
    assert recs[1]["count"] == sell["count"] and recs[1]["price"] == sell["price_cents"] / 100


def _raising_journal(monkeypatch, stage="finish"):
    from kalshi_toolbox.agent.submissions import SubmissionJournal

    def boom(*_a, **_k):
        raise OSError("disk full")
    monkeypatch.setattr(SubmissionJournal, stage, boom)


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_acknowledgment_survives_a_failed_journal_write(side, tmp_path, monkeypatch):
    _raising_journal(monkeypatch)
    client = _FillClient({"order_id": "accepted", "fill_count_fp": "1.00"})
    common = dict(ticker="KXX-1", dry=False, journal_path=str(tmp_path / "j.jsonl"))
    if side == "buy":
        client.held = "0.00"
        result = asyncio.run(place_guarded_order(
            client, side="no", count=5, price=0.60, est_prob=0.80, governor=_Governor(),
            policy_path=str(tmp_path / "none.json"), **common))
    else:
        result = asyncio.run(close_position(client, **common))
    assert len(client.placed) == 1
    assert result["ok"] and result["order_id"] == "accepted" and result["fill_count"] == 1
    assert result["client_order_id"] == client.placed[0]["client_order_id"]
    assert not result["journaled"] and "do not resend" in result["warning"]


async def _submit(action, client, tmp_path, **kwargs):
    common = dict(ticker="KXX-1", dry=False, journal_path=str(tmp_path / "j.jsonl"))
    client.held = "0.00" if action == "buy" else "5.00"
    if action == "buy":
        return await place_guarded_order(
            client, side="no", count=5, price=0.60, est_prob=0.80, governor=_Governor(),
            expiration_ts=2_000_000_000, policy_path=str(tmp_path / "none.json"), **common, **kwargs)
    return await close_position(client, **common, **kwargs)


@pytest.mark.parametrize("action", ["buy", "sell"])
async def test_cannot_write_intent_means_no_dispatch(action, tmp_path, monkeypatch, caplog):
    _raising_journal(monkeypatch, "reserve")
    client = _UnknownClient({})
    result = await _submit(action, client, tmp_path)
    assert result["reason"] == "journal_unavailable" and not result["journaled"]
    assert not client.placed
    assert "disk full" not in str(result) + caplog.text


@pytest.mark.parametrize("action", ["buy", "sell"])
async def test_crash_after_dispatch_leaves_one_intent_and_blocks_both_routes(action, tmp_path):
    from kalshi_toolbox.agent.journal import load_journal

    class Interrupted(_FillClient):
        async def place_order(self, **kw):
            self.placed.append(kw)
            # The cooperating lock must have been released and the data durable by now.
            self.before = load_journal(str(tmp_path / "j.jsonl"), strict=True)
            raise asyncio.CancelledError

    client = Interrupted({})
    with pytest.raises(asyncio.CancelledError):
        await _submit(action, client, tmp_path)
    records = load_journal(str(tmp_path / "j.jsonl"), strict=True)
    assert client.before == records and len(records) == 1
    row = records[0]
    assert row["order_id"] is None and row["status"] == "pending"
    kw = client.placed[0]
    assert all(row[k] == kw[k] for k in ("client_order_id", "ticker", "action", "side", "count"))
    assert row["order_type"] == "limit" and row["price"] * 100 == kw[kw["side"] + "_price"]
    assert row.get("expiration_ts") == kw.get("expiration_ts")
    if action == "sell":
        assert kw["reduce_only"] is True and row["reduce_only_ioc"] is True
        assert "expiration_ts" not in row
    else:
        assert "reduce_only" not in kw and "reduce_only_ioc" not in row
    for attempt in ("sell", "buy"):
        again = await _submit(attempt, client, tmp_path, submission_route="simulation")
        assert not again["ok"] and again["reason"] == "pending_order"
    assert client.placed == [kw]
    if action == "sell":
        from kalshi_toolbox.agent.pending import apply_receipt

        receipt = dict(
            ticker=row["ticker"], order_id="sale", client_order_id=row["client_order_id"],
            book_side="ask", initial_count_fp="5.00", remaining_count_fp="0.00",
            fill_count_fp="2.00", status="canceled", time_in_force="immediate_or_cancel",
            reduce_only=True, yes_price_dollars="0.40", no_price_dollars="0.60",
            taker_fill_cost_dollars="0", maker_fill_cost_dollars="0", average_fill_price="0.41",
        )
        for conflict in (dict(time_in_force="good_till_canceled"), dict(reduce_only=False),
                         dict(status="resting", remaining_count_fp="3.00")):
            assert apply_receipt(row, dict(receipt, **conflict)) == (row, "")
        restored, changed = apply_receipt(row, receipt)
        assert changed and restored["count"] == 2 and restored["original_count"] == 5
        assert restored["price"] == 0.41 and restored["reduce_only_ioc"] is True


@pytest.mark.parametrize("fields,expected", [
    ({}, "unverified"),
    ({"fill_count": "0.00"}, "unfilled"),
    ({"fill_count_fp": "2.50"}, "partial"),
    ({"fill_count": "5.00"}, "filled"),
])
async def test_close_acknowledgement_separates_order_from_execution(tmp_path, fields, expected):
    client = _FillClient({"order_id": "sale", **fields})
    out = await _submit("sell", client, tmp_path)
    assert out["ok"] and out["journaled"] and out["execution_status"] == expected
    assert out["reduce_only_ioc"] is True and out["count"] == 5
    assert len(client.placed) == 1 and client.placed[0]["reduce_only"] is True
    saved = json.loads((tmp_path / "j.jsonl").read_text())
    assert saved["reduce_only_ioc"] is True and saved["order_id"] == "sale"
    assert saved["count"] == 5 and "terminal_receipt" not in saved


@pytest.mark.parametrize("fields", [
    {"reduce_only_ioc": False}, {"reduce_only_ioc": 1}, {"reduce_only": False},
    {"time_in_force": "good_till_canceled"}, {"expiration_time": 2_000_000_000},
    {"remaining_count": "5.00", "status": "resting"}, {},
])
async def test_missing_or_inconsistent_close_terms_leave_a_hold(tmp_path, fields):
    class Adapter(_FillClient):
        async def place_order(self, **kw):
            self.placed.append(kw)
            return {"order_id": "sale", "fill_count": "0", **(
                {"reduce_only_ioc": True, **fields} if fields else {})}

    client = Adapter({})
    result = await _submit("sell", client, tmp_path)
    assert not result["ok"] and result["reason"] == "outcome_unknown"
    assert result["execution_status"] == "unverified"
    saved = json.loads((tmp_path / "j.jsonl").read_text())
    assert saved["reduce_only_ioc"] is True and saved["status"] == "pending"
    assert (await _submit("sell", client, tmp_path))["reason"] == "pending_order"
    assert len(client.placed) == 1


@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize("exception", [TimeoutError, RuntimeError])
async def test_ambiguous_exception_is_private_and_durable(action, exception, tmp_path, caplog):
    class Unclear(_FillClient):
        async def place_order(self, **kw):
            self.placed.append(kw)
            raise exception("private server details")

    client = Unclear({})
    result = await _submit(action, client, tmp_path)
    assert not result["ok"] and result["reason"] == "outcome_unknown" and result["journaled"]
    assert result["client_order_id"] == client.placed[0]["client_order_id"]
    assert "private server details" not in str(result) + caplog.text
    assert result["client_order_id"] not in caplog.text
    assert json.loads((tmp_path / "j.jsonl").read_text())["status"] == "pending"


@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize("status", [400, 408, 409, 503, None])
async def test_only_positive_rejections_release_the_hold(action, status, tmp_path):
    from kalshi_toolbox.clients.kalshi_client import KalshiAPIError, KalshiOrderBlocked
    from kalshi_toolbox.agent.attribution import review_sources

    class Refused(_FillClient):
        async def place_order(self, **kw):
            self.placed.append(kw)
            if status is None:
                raise KalshiOrderBlocked("private client detail")
            raise KalshiAPIError("private request", status_code=status)

    if status is None:
        with pytest.raises(KalshiOrderBlocked, match="^ORDER_BLOCKED$"):
            await _submit(action, Refused({}), tmp_path)
    else:
        result = await _submit(action, Refused({}), tmp_path)
        assert not result["ok"] and result["journaled"]
        assert "private" not in str(result)
    row = json.loads((tmp_path / "j.jsonl").read_text())
    assert "private" not in str(row)
    retry = _FillClient({"order_id": "unrelated"})
    later = await _submit("buy", retry, tmp_path)
    if status in (400, None):
        assert row["status"] == "rejected" and row["voided"] is True
        if status is not None:
            assert result["reason"] == "order_rejected"
        assert later["ok"]
        assert "journal_gap" not in review_sources([], [row], [])["issues"]
    else:
        assert row["status"] == "pending" and result["reason"] == "outcome_unknown"
        assert later["reason"] == "pending_order" and not retry.placed


@pytest.mark.parametrize("pause", ["market", "dispatch"])
async def test_parallel_workers_do_not_spend_the_same_snapshot_twice(tmp_path, pause):
    ready, release = asyncio.Event(), asyncio.Event()

    class Slow(_FillClient):
        async def get_market(self, ticker):
            if pause == "market":
                ready.set()
                await release.wait()
            return await super().get_market(ticker)

        async def place_order(self, **kw):
            self.placed.append(kw)
            if pause == "dispatch":
                ready.set()
                await release.wait()
            return {"order_id": "slow", "reduce_only_ioc": kw["reduce_only"]}

    slow, fast = Slow({}), _FillClient({"order_id": "fast"})
    task = asyncio.create_task(_submit("sell", slow, tmp_path))
    try:
        await asyncio.wait_for(ready.wait(), 2)
        now = await _submit("buy", fast, tmp_path)
    finally:
        release.set()
    earlier = await task
    winner, loser = (now, earlier) if pause == "market" else (earlier, now)
    assert winner["ok"] and not loser["ok"]
    assert loser["reason"] in {"pending_order", "journal_changed"}
    assert len(slow.placed) + len(fast.placed) == 1
    assert json.loads((tmp_path / "j.jsonl").read_text())["order_id"] == winner["order_id"]


async def test_duplicate_exchange_order_id_cannot_be_claimed_twice(tmp_path):
    first = await _submit("buy", _FillClient({"order_id": "same"}), tmp_path)
    second = await _submit("sell", _FillClient({"order_id": "same"}), tmp_path)
    assert first["ok"] and not second["ok"] and second["reason"] == "outcome_unknown"
    rows = [json.loads(line) for line in (tmp_path / "j.jsonl").read_text().splitlines()]
    assert [row["order_id"] for row in rows] == ["same", None]
    assert rows[1]["status"] == "pending"


async def test_duplicate_request_is_refused_before_dispatch(tmp_path, monkeypatch):
    import uuid

    monkeypatch.setattr(uuid, "uuid4", lambda: "same-request")
    client = _FillClient({"order_id": "first"})
    assert (await _submit("sell", client, tmp_path))["ok"]
    second = await _submit("buy", client, tmp_path)
    assert not second["ok"] and len(client.placed) == 1


async def test_restart_matches_an_archived_partial_by_exact_id(tmp_path):
    from kalshi_toolbox.agent.journal import load_journal, write_journal
    from kalshi_toolbox.agent.pending import resolve_pending

    path = str(tmp_path / "j.jsonl")
    result = await _submit("buy", _UnknownClient({}), tmp_path)
    original = load_journal(path, strict=True)

    class Receipts:
        async def get_orders(self, **kw):
            return {"orders": [], "cursor": ""}

        async def get_historical_orders(self, **kw):
            return {"orders": [{
                "order_id": "late", "client_order_id": result["client_order_id"],
                "ticker": "KXX-1", "book_side": "ask", "status": "canceled",
                "fill_count_fp": "1.25", "initial_count_fp": "5.00", "remaining_count_fp": "0.00",
                "no_price_dollars": "0.60", "yes_price_dollars": "0.40",
                "expiration_time": "2033-05-18T03:33:20Z", "taker_fill_cost_dollars": "0.6250",
                "maker_fill_cost_dollars": "0.0000",
            }], "cursor": ""}

    updated, changes = await resolve_pending(original, Receipts())
    assert len(changes) == 1
    assert updated[0]["order_id"] == "late" and updated[0]["count"] == 1.25
    assert updated[0]["original_count"] == 5 and updated[0]["price"] == 0.5
    write_journal(updated, path, expected=original)
    assert (await _submit("buy", _FillClient({"order_id": "new"}), tmp_path))["ok"]
    assert [row["order_id"] for row in load_journal(path)] == ["late", "new"]


async def test_leave_concurrent_unrelated_append_intact(tmp_path):
    from kalshi_toolbox.agent.journal import append_decision, load_journal, make_decision_record

    path = str(tmp_path / "j.jsonl")
    extra = make_decision_record("OTHER", "no", 1, 0.4, order_id="other")

    class Concurrent(_FillClient):
        async def place_order(self, **kw):
            append_decision(extra, path)
            return await super().place_order(**kw)

    result = await _submit("sell", Concurrent({"order_id": "first"}), tmp_path)
    assert result["ok"] and result["journaled"]
    first, last = load_journal(path, strict=True)
    assert first["order_id"] == "first" and last == extra


async def test_no_dispatch_when_history_would_expose_a_private_intent(tmp_path):
    import os

    if os.name != "posix":
        pytest.skip("POSIX permission bits")
    path = tmp_path / "j.jsonl"
    path.touch()
    path.chmod(0o644)
    client = _FillClient({"order_id": "first"})
    result = await _submit("buy", client, tmp_path)
    assert not result["ok"] and result["reason"] == "journal_not_private"
    assert not client.placed and not path.read_text()


async def test_invalid_order_fails_before_durable_intent(tmp_path):
    client = _FillClient({"order_id": "first"})
    result = await _submit("buy", client, tmp_path, type_="other")
    assert not result["ok"] and not client.placed and not (tmp_path / "j.jsonl").exists()


@pytest.mark.parametrize("data", [
    '{"status":"pending","ticker":"ONE"}', '{"status":"broken"',
    '{"client_order_id":"ambiguous","order_id":null}',
    '{"order_id":"first","order_id":"second"}', '{}', '[]',
])
async def test_broken_history_does_not_allow_another_dispatch(data, tmp_path):
    path = tmp_path / "j.jsonl"
    path.write_text(data)
    path.chmod(0o600)
    client = _FillClient({"order_id": "later"})
    res = await _submit("buy", client, tmp_path)
    assert not res["ok"] and not client.placed and path.read_text() == data


@pytest.mark.parametrize("content", ['{"blocks": [{"dimens', '[1, 2]', '"text"', ''])
def test_an_unreadable_policy_file_refuses_before_any_market_call(tmp_path, content):
    # The file exists but can't be read as a policy, so its blocks are unknown.
    # Trading on would silently switch the gate off.
    p = tmp_path / "edge_policy.json"
    p.write_text(content)
    res = asyncio.run(place_guarded_order(
        _NoMarketClient(), ticker="KXCPI-26JUN-3", side="no", count=10,
        price=0.95, est_prob=0.97, governor=_Governor(), dry=True,
        policy_path=str(p)))
    assert res["ok"] is False
    assert res["reason"] == "policy_unreadable"


@pytest.mark.parametrize("content", ["not json", "[1, 2]"])
def test_override_policy_passes_an_unreadable_policy_file_and_records_it(tmp_path, content):
    p = tmp_path / "edge_policy.json"
    p.write_text(content)
    res = asyncio.run(place_guarded_order(
        _MarketClient(no_ask=0.95), ticker="KXX-1", side="no", count=10, price=0.60,
        est_prob=0.97, governor=_Governor(), dry=True, policy_path=str(p),
        override_policy=True, journal_path=str(tmp_path / "journal.jsonl")))
    assert res["ok"] is True
    assert res["policy_note"] == {"overridden_unreadable_policy": str(p)}


def test_a_missing_policy_file_still_means_no_opinion(tmp_path):
    with pytest.raises(_ReachedMarket):
        asyncio.run(place_guarded_order(
            _NoMarketClient(), ticker="KXCPI-26JUN-3", side="no", count=10,
            price=0.95, est_prob=0.97, governor=_Governor(), dry=True,
            policy_path=str(tmp_path / "absent.json")))


_TOO_BIG_FOR_A_FLOAT = "1" + "0" * 400

_MALFORMED_POLICIES = [
    '{"blocks": {}}', '{"blocks": ""}', '{"blocks": null}', '{"blocks": 1}', '{"blocks": "x"}',
    '{"blocks": [{}]}', '{"blocks": [1]}', '{"blocks": [{"dimension": "category"}]}',
    '{"blocks": [{"dimension": 1, "label": "KXCPI"}]}',
    '{"blocks": [{"dimension": "categry", "label": "KXCPI"}]}',
    '{"blocks": [{"dimension": "side", "label": "no"}]}',
    '{"blocks": [{"dimension": "category", "label": ["KXCPI"]}]}',
    '{"warnings": [{"dimension": "category", "label": "KXCPI"}]}',
    '{"warnings": [{"dimension": "side", "label": 1}]}',
    '{"haircuts": [{"lo": 1.0, "hi": 0.9, "shrink_to": 0.5}]}',
    '{"haircuts": [{"lo": null, "hi": "x", "shrink_to": 0.5}]}',
    '{"haircuts": [{"lo": "x", "hi": null, "shrink_to": 0.5}]}',
    '{"blocks": [], "meta": ' + "[" * 10000 + "0" + "]" * 10000 + '}',
    '{"warnings": {}}', '{"warnings": [{}]}',
    '{"haircuts": null}', '{"haircuts": [{}]}',
    '{"haircuts": [{"lo": 0.9, "hi": 1.0}]}',
    '{"haircuts": [{"lo": "x", "hi": 1.0, "shrink_to": 0.5}]}',
    '{"haircuts": [{"lo": 0.9, "hi": "x", "shrink_to": 0.5}]}',
    '{"haircuts": [{"lo": 0.9, "hi": 1.0, "shrink_to": 5.0}]}',
    '{"haircuts": [{"lo": 0.9, "hi": 1.0, "shrink_to": -0.1}]}',
    '{"haircuts": [{"lo": 0.9, "hi": 1.0, "shrink_to": true}]}',
    '{"haircuts": [{"lo": 0.9, "hi": 1.0, "shrink_to": NaN}]}',
    '{"haircuts": [{"lo": NaN, "hi": 1.0, "shrink_to": 0.5}]}',
    '{"haircuts": [{"lo": 0.9, "hi": 1.0, "shrink_to": ' + _TOO_BIG_FOR_A_FLOAT + '}]}',
    '{"haircuts": [{"lo": ' + _TOO_BIG_FOR_A_FLOAT + ', "hi": 1.0, "shrink_to": 0.5}]}',
    '{"haircuts": [{"lo": 0.9, "hi": ' + _TOO_BIG_FOR_A_FLOAT + ', "shrink_to": 0.5}]}',
]


@pytest.mark.parametrize("content", _MALFORMED_POLICIES)
def test_a_malformed_policy_refuses_before_any_market_call(tmp_path, content):
    p = tmp_path / "edge_policy.json"
    p.write_text(content)
    res = asyncio.run(place_guarded_order(
        _NoMarketClient(), ticker="KXCPI-26JUN-3", side="no", count=10,
        price=0.95, est_prob=0.97, governor=_Governor(), dry=True,
        policy_path=str(p)))
    assert res["ok"] is False
    assert res["reason"] == "policy_unreadable"
    assert res["policy_path"] == str(p)


@pytest.mark.parametrize("content", _MALFORMED_POLICIES)
def test_override_passes_a_malformed_policy_without_crashing(tmp_path, content):
    p = tmp_path / "edge_policy.json"
    p.write_text(content)
    res = asyncio.run(place_guarded_order(
        _MarketClient(no_ask=0.95), ticker="KXX-1", side="no", count=10, price=0.60,
        est_prob=0.97, governor=_Governor(), dry=True, policy_path=str(p),
        override_policy=True, journal_path=str(tmp_path / "journal.jsonl")))
    assert res["ok"] is True
    assert res["policy_note"] == {"overridden_unreadable_policy": str(p)}


@pytest.mark.parametrize("content", [
    '{}', '{"meta": {}}', '{"blocks": [], "warnings": [], "haircuts": []}',
    '{"haircuts": [{"lo": null, "hi": null, "shrink_to": 0.5}]}',
    '{"blocks": [{"dimension": "category", "label": "OTHER"}]}',
    '{"blocks": [{"dimension": "method", "label": "OTHER"}]}',
    '{"warnings": [{"dimension": "side", "label": "yes"}]}',
    '{"haircuts": [{"lo": 0.1, "hi": 0.1, "shrink_to": 0.5}]}',
    '{"haircuts": [{"lo": null, "hi": 0.5, "shrink_to": 0.5}]}',
    '{"haircuts": [{"lo": 0.5, "hi": null, "shrink_to": 0.5}]}',
])
def test_a_well_formed_policy_with_no_matching_rule_proceeds(tmp_path, content):
    p = tmp_path / "edge_policy.json"
    p.write_text(content)
    with pytest.raises(_ReachedMarket):
        asyncio.run(place_guarded_order(
            _NoMarketClient(), ticker="KXCPI-26JUN-3", side="no", count=10,
            price=0.95, est_prob=0.97, governor=_Governor(), dry=True,
            policy_path=str(p)))


def test_a_directory_at_the_policy_path_refuses(tmp_path):
    p = tmp_path / "edge_policy.json"
    p.mkdir()
    res = asyncio.run(place_guarded_order(
        _NoMarketClient(), ticker="KXCPI-26JUN-3", side="no", count=10,
        price=0.95, est_prob=0.97, governor=_Governor(), dry=True,
        policy_path=str(p)))
    assert res["reason"] == "policy_unreadable"


def test_an_override_of_an_unreadable_policy_reaches_the_journal(tmp_path):
    p = tmp_path / "edge_policy.json"
    p.write_text("not json")
    journal = tmp_path / "j.jsonl"
    res = asyncio.run(place_guarded_order(
        _MarketClient(no_ask=0.95), ticker="KXX-1", side="no", count=2, price=0.60,
        est_prob=0.97, governor=_Governor(), dry=False, policy_path=str(p),
        override_policy=True, journal_path=str(journal)))
    assert res["ok"] is True
    record = json.loads(journal.read_text().splitlines()[-1])
    assert record["policy_note"] == {"overridden_unreadable_policy": str(p)}


def test_cap_count_refuses_a_zero_or_negative_price():
    # Dividing by a bad price would size an order from nonsense, or crash.
    assert cap_count(5, price_cents=0, equity_cents=80000, cash_cents=60000) == (0, "invalid price")
    assert cap_count(5, price_cents=-1, equity_cents=80000, cash_cents=60000) == (0, "invalid price")


def test_a_non_string_ticker_never_reaches_a_request_path():
    for bad in (None, 7, ["KXA"], b"KXA"):
        assert _normalize_ticker(bad) is None
    assert _normalize_ticker(" kxa-1 ") == "KXA-1"


def test_method_gate_cannot_disappear_after_chdir(tmp_path, monkeypatch):
    from kalshi_toolbox.agent.policy import save_policy

    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path / "private"))
    save_policy({"blocks": [{"dimension": "method", "label": "baseline"}]})
    monkeypatch.chdir(tmp_path)
    result = asyncio.run(place_guarded_order(
        _NoMarketClient(), ticker="DEMO", side="yes", count=1, price=0.5,
        method="baseline", governor=_Governor()))
    assert result["reason"] == "blocked_by_policy"
    assert not (tmp_path / "data").exists()
