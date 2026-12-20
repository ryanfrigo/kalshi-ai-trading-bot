"""A stored exit reference must never trigger a cancellation or replacement.

Use explicit GET-only reconciliation to inspect older resting exits.
"""
import asyncio
from datetime import datetime

import pytest

from tests.market_fixtures import bid_book, with_bids

from tests.exit_fixtures import sell_response

from kalshi_toolbox.jobs.execute import place_sell_limit_order, place_stop_loss_orders, reconcile_resting_exit
from kalshi_toolbox.utils.database import DatabaseManager, Position

T = "SX-1"


class FakeKalshi:
    """One NO holding and our stored resting exit "o1"; new sells fill in full."""

    def __init__(self, no_bid_cents=30, held=10.0, o1_cents=50, o1_filled=0.0):
        self.no_bid, self.held = no_bid_cents, held
        self.o1 = {"order_id": "o1", "ticker": T, "status": "resting",
                   "no_price_dollars": f"{o1_cents / 100:.4f}", "filled": o1_filled}
        self.calls, self.sent = [], []

    async def get_market(self, ticker):
        return {"market": with_bids(ticker, no=self.no_bid)}

    async def get_orderbook(self, ticker, depth=1):
        return bid_book(with_bids(ticker, no=self.no_bid))

    async def _held_on_side(self, ticker, side):
        return self.held

    async def get_orders(self, ticker=None, status=None):
        o = self.o1
        rest = [] if o["status"] != "resting" else [{
            "order_id": "o1", "ticker": T, "outcome_side": "yes",
            "remaining_count_fp": f"{10 - o['filled']:.2f}"}]
        return {"orders": rest, "cursor": ""}

    async def get_order(self, oid):
        self.calls.append(("get_order", oid))
        o = self.o1
        return {"order": {"order_id": oid, "ticker": T, "status": o["status"],
                          "client_order_id": "earlier", "created_time": "2026-01-01T00:00:00Z",
                          "initial_count_fp": "10.00", "remaining_count_fp": f"{10 - o['filled']:.2f}",
                          "outcome_side": "yes", "book_side": "bid",
                          "no_price_dollars": o["no_price_dollars"],
                          "yes_price_dollars": f"{1 - float(o['no_price_dollars']):.4f}",
                          "fill_count_fp": f"{o['filled']:.2f}"}}

    async def _make_authenticated_request(self, method, path, params):
        assert method == "GET"
        if path.endswith("/historical/fills"):
            return {"fills": [], "cursor": ""}
        assert path.endswith("/portfolio/fills") and params["order_id"] == "o1"
        return {"cursor": "", "fills": [
            dict(fill_id="x", trade_id="x", order_id="o1", ticker=T, book_side="bid",
                 created_time="2026-01-01T00:00:01Z", count_fp="4.00", fee_cost="0",
                 yes_price_dollars="0.50", no_price_dollars="0.50", is_taker=True)
        ]}

    async def cancel_order(self, oid):
        self.calls.append(("cancel_order", oid))
        raise AssertionError("A stored exit ID never grants cancellation authority")

    async def place_order(self, **kw):
        self.calls.append(("place_order", kw.get("no_price")))
        self.sent.append(kw)
        self.held -= kw["count"]
        return sell_response(kw, oid="o2")


async def _db(tmp_path, exit_order=("o1", 0.0)):
    db = DatabaseManager(db_path=str(tmp_path / "t.db"))
    await db.initialize()
    pos = Position(market_id=T, side="NO", entry_price=0.60, quantity=10,
                   timestamp=datetime.now(), rationale="r", live=True, status="open")
    pos.id = await db.add_position(pos)
    if exit_order:
        await db.set_exit_order(pos.id, *exit_order)
    return db


def _stop(tmp_path, client, live=True, exit_order=("o1", 0.0)):
    async def go():
        db = await _db(tmp_path, exit_order)
        res = await place_stop_loss_orders(db, client, stop_loss_threshold=-0.15, live=live)
        return res, await db.get_position_by_market_id(T), await db.get_all_trade_logs()
    return asyncio.run(go())


def test_stop_loss_sells_at_the_bid_not_above_it(tmp_path):
    # Entry 60c, NO bid gapped to 40c. Old code sent 50c (entry * 0.835) and rested.
    c = FakeKalshi(no_bid_cents=40)
    c.o1["status"] = "canceled"  # no live resting exit in this case
    _, pos, logs = _stop(tmp_path, c, exit_order=None)
    assert [kw["no_price"] for kw in c.sent] == [40]
    assert pos is None and [(trade.quantity, trade.exit_price) for trade in logs] == [(10, 0.40)]


@pytest.mark.parametrize("existing", ["o1", "coid:pending"])
@pytest.mark.parametrize("price", [20, 30, 50])
@pytest.mark.parametrize("state,filled", [
    ("resting", 0), ("resting", 4), ("canceled", 2), ("executed", 10),
])
def test_price_change_never_authorizes_replacement(tmp_path, existing, price, state, filled):
    client = FakeKalshi(no_bid_cents=30, o1_cents=price, o1_filled=filled)
    client.o1["status"] = state
    res, pos, logs = _stop(tmp_path, client, exit_order=(existing, 0.0))
    assert res["orders_placed"] == 0 and not client.calls and not client.sent
    assert pos.exit_order_id == existing and pos.quantity == 10 and not logs
    assert pos.exit_order_filled == 0 and not pos.exit_order_read_failures


@pytest.mark.parametrize("call", ["stop_loss", "sell_helper"])
def test_paper_mode_never_cancels_or_sends(tmp_path, call):
    c = FakeKalshi(no_bid_cents=30, o1_cents=50)

    async def go():
        db = await _db(tmp_path)
        if call == "stop_loss":
            await place_stop_loss_orders(db, c, stop_loss_threshold=-0.15, live=False)
        else:
            (p,) = await db.get_open_live_positions()
            assert await place_sell_limit_order(p, 0.30, db, c, live=False) is False
        return await db.get_position_by_market_id(T)

    pos = asyncio.run(go())
    assert c.calls == [] and c.sent == []
    assert pos.exit_order_id == "o1" and pos.quantity == 10


@pytest.mark.parametrize("conflict", [
    {"order_id": "other"}, {"ticker": "wrong-market"}, {"subaccount_number": 1},
    {"book_side": "ask"}, {"fill_count_fp": "10.01"}, {"fill_count_fp": True},
    {"fill_count_fp": "10.00"}, {"status": "bogus"},
    {"no_price_dollars": "0.2400", "yes_price_dollars": "0.7600"},
    {"fill_count_fp": "3.00"},
])
async def test_conflicting_history_keeps_the_exit_and_refuses_a_new_sale(tmp_path, conflict):
    from decimal import Decimal

    class Conflicting(FakeKalshi):
        async def get_order(self, oid):
            reply = await super().get_order(oid)
            reply["order"].update(conflict)
            return reply

    client = Conflicting(o1_filled=4.0)
    db = await _db(tmp_path)
    pos = await db.get_position_by_market_id(T)
    result = await reconcile_resting_exit(
        pos, client, db, observed_limit=Decimal("0.50"), observed_count=Decimal("4.0"),
    )
    assert result == "unchanged"
    held = await db.get_position_by_market_id(T)
    assert held.exit_order_read_failures == 1 and held.exit_order_id == "o1" and held.quantity == 10
    assert not await place_sell_limit_order(held, 0.30, db, client, live=True)
    assert client.calls == [("get_order", "o1")] and not client.sent
    assert not await db.get_all_trade_logs()


class RowChangesKalshi(FakeKalshi):
    """Another pass re-points the row's exit order while we read ours."""
    db = None

    async def get_order(self, oid):
        if self.db is not None:
            (p,) = await self.db.get_open_live_positions()
            await self.db.set_exit_order(p.id, "o9", 0.0)
            self.db = None
        return await super().get_order(oid)


class RowSwappedKalshi(FakeKalshi):
    """Our row is closed and a new row on the same market, side and exit id replaces it."""
    db = None

    async def get_order(self, oid):
        if self.db is not None:
            db, self.db = self.db, None
            (p,) = await db.get_open_live_positions()
            await db.update_position_status(p.id, "closed")
            new = Position(market_id=T, side="NO", entry_price=0.60, quantity=10,
                           timestamp=datetime.now(), rationale="r2", live=True, status="open")
            # A recorded order on a closed row still blocks replacement.
            assert await db.add_position(new) is None
            await db.set_exit_order(p.id, None, None)
            new.id = await db.add_position(new)
            assert new.id is not None and new.id != p.id
            await db.set_exit_order(new.id, "o1", 0.0)
        return await super().get_order(oid)


@pytest.mark.parametrize("adapter", [RowChangesKalshi, RowSwappedKalshi])
async def test_competing_writer_during_review_cannot_authorize_a_sale(tmp_path, adapter):
    db = await _db(tmp_path)
    client = adapter(o1_filled=4.0)
    client.db = db
    pos = await db.get_position_by_market_id(T)
    assert await reconcile_resting_exit(pos, client, db) == "stale"
    assert not await place_sell_limit_order(pos, 0.30, db, client, live=True)
    (current,) = await db.get_open_live_positions()
    assert (current.id != pos.id) == (adapter is RowSwappedKalshi)
    assert current.quantity == 10 and current.exit_order_id == (
        "o9" if adapter is RowChangesKalshi else "o1"
    )
    assert client.calls == [("get_order", "o1")] * 2 and not client.sent
    assert not await db.get_all_trade_logs()
