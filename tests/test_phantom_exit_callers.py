"""Exit sells must reconcile what filled and never sell what we don't hold.

place_profit_taking_orders / place_stop_loss_orders sent sells but never logged
the exit or closed/shrank the position, so a filled sell left a phantom open
row that a later cycle could sell again, opening the other side. Every exit
sell now caps its count at contracts held on the exchange minus our resting
sells (fail closed), and the callers record only what the fill count says sold.

Kalshi is faked (no network); the DB is a temp SQLite file. Prices: entry 40c;
a 60c YES bid trips profit-take, 30c trips stop-loss.
"""
import asyncio
import types
from datetime import datetime
from unittest.mock import AsyncMock, patch

import pytest

from tests.market_fixtures import bid_book, with_bids

from tests.exit_fixtures import sell_response

from kalshi_toolbox.jobs.execute import (place_profit_taking_orders, place_sell_limit_order,
                              place_stop_loss_orders)
from kalshi_toolbox.utils.database import DatabaseManager, Position

CALLERS = {
    "profit": (place_profit_taking_orders, 60),
    "stop": (place_stop_loss_orders, 30),
}


def _rest_sell(ticker, side, n):
    """A resting sell as GET /portfolio/orders documents it: no side/action, _fp counts.

    https://docs.kalshi.com/api-reference/orders/get-orders - sell-yes is
    outcome_side 'no' / book_side 'ask'; sell-no is 'yes' / 'bid'.
    """
    outcome = "no" if side == "yes" else "yes"
    return {"order_id": "r1", "ticker": ticker, "outcome_side": outcome,
            "book_side": "bid" if outcome == "yes" else "ask",
            "remaining_count_fp": f"{n:.2f}", "status": "resting"}


class FakeKalshi:
    """Exchange state: held contracts and our resting sells; fills move both."""

    def __init__(self, yes_cents=60, held=10.0, resting=None, ioc=True, fill=None,
                 positions_fail=False, orders_fail=False):
        self.yes_cents, self.held, self.ioc, self.fill = yes_cents, held, ioc, fill
        self.resting = list(resting or [])
        self.positions_fail, self.orders_fail = positions_fail, orders_fail
        self.sent = []  # count of every sell actually sent

    async def get_market(self, ticker):
        return {"market": with_bids(ticker, yes=self.yes_cents)}

    async def get_orderbook(self, ticker, depth=1):
        return bid_book(with_bids(ticker, yes=self.yes_cents))

    async def _held_on_side(self, ticker, side):
        return None if self.positions_fail else self.held

    async def get_orders(self, ticker=None, status=None):
        if self.orders_fail:
            raise RuntimeError("HTTP 503")
        return {"orders": list(self.resting), "cursor": ""}

    async def place_order(self, **kw):
        count = kw["count"]
        self.sent.append(count)
        filled = count if self.fill is None else min(self.fill, count)
        self.held -= filled
        if not self.ioc and count > filled:
            self.resting.append(_rest_sell(kw["ticker"], kw["side"], count - filled))
        return sell_response(kw, filled, ioc=self.ioc)


def _logged(capsys, caplog):
    """Log text from either sink: structlog prints or goes via stdlib logging,
    depending on which test configured it first."""
    return capsys.readouterr().out + caplog.text


async def _setup(tmp_path, quantity=10, side="YES"):
    db = DatabaseManager(db_path=str(tmp_path / "t.db"))
    await db.initialize()
    pos = Position(market_id="PH-1", side=side, entry_price=0.40, quantity=quantity,
                   timestamp=datetime.now(), rationale="r", live=True, status="open")
    pos.id = await db.add_position(pos)
    return db, pos


def _run(tmp_path, kind, client, cycles=1):
    fn, _ = CALLERS[kind]
    client.yes_cents = CALLERS[kind][1]

    async def go():
        db, _ = await _setup(tmp_path)
        results = [await fn(db_manager=db, kalshi_client=client, live=True) for _ in range(cycles)]
        return results, await db.get_position_by_market_id("PH-1"), await db.get_all_trade_logs()
    return asyncio.run(go())


@pytest.mark.parametrize("kind", CALLERS)
def test_full_fill_closes_position_and_logs_exit(tmp_path, kind):
    client = FakeKalshi()
    results, after, logs = _run(tmp_path, kind, client)
    assert after is None  # get_position_by_market_id returns open rows only
    assert len(logs) == 1 and logs[0].quantity == pytest.approx(10)
    assert results[0]["orders_placed"] == 1


@pytest.mark.parametrize("kind", CALLERS)
def test_partial_fill_logs_sold_part_and_shrinks(tmp_path, kind, capsys, caplog):
    client = FakeKalshi(fill=4)
    _, after, logs = _run(tmp_path, kind, client)
    assert after.status == "open" and after.quantity == pytest.approx(6)
    assert len(logs) == 1 and logs[0].quantity == pytest.approx(4)
    assert logs[0].pnl == pytest.approx((logs[0].exit_price - 0.40) * 4)
    out = _logged(capsys, caplog)
    assert "Partial sale recorded" in out and "filled 4.0 of 10" not in out
    assert "Failed to place" not in out


@pytest.mark.parametrize("kind", CALLERS)
def test_full_fill_is_not_sold_again_next_cycle(tmp_path, kind):
    client = FakeKalshi(ioc=True)
    _run(tmp_path, kind, client, cycles=2)
    assert client.sent == [10]


@pytest.mark.parametrize("kind", CALLERS)
def test_resting_gtc_is_not_recorded_as_sold_or_sold_twice(tmp_path, kind):
    client = FakeKalshi(ioc=False, fill=0)
    _, after, logs = _run(tmp_path, kind, client, cycles=2)
    assert after.status == "open" and after.quantity == 10
    assert logs == []
    assert client.sent == [10]


@pytest.mark.parametrize("kind", CALLERS)
def test_gtc_partial_remainder_resting_is_not_resold(tmp_path, kind):
    client = FakeKalshi(ioc=False, fill=4)
    _run(tmp_path, kind, client, cycles=2)
    assert client.sent == [10]  # Contradictory reply leaves a durable hold.


# --- the sellable guard, at place_sell_limit_order (every exit path uses it) ---

def _sell(tmp_path, client, side="YES"):
    async def go():
        db, pos = await _setup(tmp_path, side=side)
        order = {}
        ok = await place_sell_limit_order(position=pos, limit_price=0.30, db_manager=db,
                                          kalshi_client=client, order_out=order, live=True)
        return ok, order
    return asyncio.run(go())


def test_db_above_held_caps_sell_at_held(tmp_path):
    client = FakeKalshi(held=6.0, fill=0)
    _sell(tmp_path, client)
    assert client.sent == [6]


@pytest.mark.parametrize("rest", [
    _rest_sell("PH-1", "yes", 10),                                           # documented
    {"ticker": "PH-1", "order_id": "r2", "book_side": "ask", "remaining_count_fp": "10.00"},   # book_side only
    {"ticker": "PH-1", "order_id": "r3", "side": "yes", "action": "sell", "remaining_count": 10},  # legacy
], ids=["outcome_side", "book_side", "legacy-side-action"])
def test_resting_sell_on_book_blocks_a_second_sell(tmp_path, rest):
    client = FakeKalshi(resting=[rest])
    ok, order = _sell(tmp_path, client)
    assert ok is False and order == {} and client.sent == []


def test_resting_buy_no_counts_against_a_yes_holding(tmp_path):
    # buy-no is outcome_side 'no' like sell-yes; Kalshi nets it against our YES
    client = FakeKalshi(fill=0, resting=[{"ticker": "PH-1", "order_id": "r4", "outcome_side": "no",
                                          "remaining_count_fp": "4.00"}])
    _sell(tmp_path, client)
    assert client.sent == [6]


def test_resting_orders_for_our_own_outcome_do_not_block(tmp_path):
    # buy-yes / sell-no are positioned for YES: they add to, never sell, our YES
    client = FakeKalshi(fill=0, resting=[
        _rest_sell("PH-1", "no", 5),
        {"ticker": "PH-1", "order_id": "r5", "outcome_side": "yes", "book_side": "bid",
         "remaining_count_fp": "5.00"},
        _rest_sell("OTHER-1", "yes", 10)])
    _sell(tmp_path, client)
    assert client.sent == [10]


def test_no_holding_nets_only_orders_positioned_for_yes(tmp_path):
    # Holding NO: sell-no ('yes'/'bid') and buy-yes ('yes') are against us;
    # buy-no and sell-yes ('no') are for our NO and must not reduce the sell.
    client = FakeKalshi(fill=0, resting=[
        _rest_sell("PH-1", "no", 3),                                      # sell-no
        {"ticker": "PH-1", "order_id": "r6", "outcome_side": "yes", "remaining_count_fp": "1.00"},  # buy-yes
        {"ticker": "PH-1", "order_id": "r7", "outcome_side": "no", "remaining_count_fp": "5.00"},   # buy-no
        dict(_rest_sell("PH-1", "yes", 5), order_id="last")])                                    # sell-yes
    # The real held read: v2 reports 10 NO as a signed position_fp of -10.
    from kalshi_toolbox.clients.kalshi_client import KalshiClient

    async def positions(ticker=None):
        return {"market_positions": [{"ticker": "PH-1", "position_fp": "-10.00"}]}
    client.get_positions = positions
    client._held_on_side = types.MethodType(KalshiClient._held_on_side, client)
    ok, order = _sell(tmp_path, client, side="NO")
    assert client.sent == [6]       # 10 held - 3 sell-no - 1 buy-yes
    assert ok is False and order["order"]["order_id"] == "o1"  # IOC did not fill.


def test_unreadable_resting_order_logs_the_missing_fields(tmp_path, capsys, caplog):
    client = FakeKalshi(resting=[{"order_id": "r9", "ticker": "PH-1",
                                  "remaining_count_fp": "1.00"}])
    _sell(tmp_path, client)
    out = _logged(capsys, caplog)
    assert client.sent == []
    assert "Exit blocked." in out and "outcome_side" in out and "book_side" in out
    assert "PH-1" not in out and "r9" not in out


@pytest.mark.parametrize("client", [
    FakeKalshi(positions_fail=True),
    FakeKalshi(orders_fail=True),
    FakeKalshi(held=0.0),
    FakeKalshi(resting=[{"ticker": "PH-1", "order_id": "r8", "outcome_side": "no"}]),             # no count
    FakeKalshi(resting=[{"ticker": "PH-1", "order_id": "r9", "remaining_count_fp": "1.00"}]),     # no side
], ids=["positions-read-fails", "orders-read-fails", "nothing-held",
        "unreadable-remaining", "unreadable-side"])
def test_unconfirmable_exchange_state_sends_nothing(tmp_path, client):
    ok, order = _sell(tmp_path, client)
    assert ok is False and client.sent == []


def test_full_page_with_cursor_fails_closed(tmp_path):
    client = FakeKalshi()

    async def paged(ticker=None, status=None):
        return {"orders": [_rest_sell("PH-1", "no", 1)] * 100, "cursor": "next"}
    client.get_orders = paged
    ok, _ = _sell(tmp_path, client)
    assert ok is False and client.sent == []


def test_short_page_with_repeated_cursor_blocks_the_sell(tmp_path):
    client = FakeKalshi(fill=0)

    async def last_page(ticker=None, status=None, cursor=None):
        return {"orders": [], "cursor": "abc"}
    client.get_orders = last_page
    _sell(tmp_path, client)
    assert client.sent == []


def test_partial_exit_rationale_names_the_real_reason(tmp_path):
    _, _, logs = _run(tmp_path, "profit", FakeKalshi(fill=4))
    assert logs[0].rationale.endswith("EXIT: partial IOC fill (profit_take)")


# --- track.py close loop: no close on mere acceptance ---

def _track(tmp_path, client, yes_bid=0.46):
    from kalshi_toolbox.jobs.track import run_tracking
    # default +15%: hits take_profit_price 0.45 but not run_tracking's 20%
    # profit-taking job, so the sell comes from the close loop under test.
    client.get_market = AsyncMock(return_value={"market": {
        "status": "active", "result": None, "yes_bid_dollars": yes_bid,
        "no_bid_dollars": round(1 - yes_bid, 2)}})
    client.close = AsyncMock()

    async def go():
        db = DatabaseManager(db_path=str(tmp_path / "t.db"))
        await db.initialize()
        pos = Position(market_id="PH-1", side="YES", entry_price=0.40, quantity=10,
                       timestamp=datetime.now(), rationale="r", live=True, status="open",
                       take_profit_price=0.45, stop_loss_price=0.30)
        await db.add_position(pos)
        with patch("kalshi_toolbox.jobs.track.KalshiClient", return_value=client):
            await run_tracking(db_manager=db, live=True)
        return await db.get_position_by_market_id("PH-1"), await db.get_all_trade_logs()
    return asyncio.run(go())


def test_close_loop_unfilled_sell_keeps_position_open(tmp_path):
    client = FakeKalshi(fill=0)
    after, logs = _track(tmp_path, client)
    assert after.status == "open" and after.quantity == 10 and logs == []
    assert client.sent == [10]


def test_close_loop_filled_sell_closes_position(tmp_path):
    client = FakeKalshi()
    after, logs = _track(tmp_path, client)
    assert after is None
    assert len(logs) == 1 and logs[0].quantity == pytest.approx(10)


@pytest.mark.parametrize("filled", [0, 4])
def test_profit_job_and_close_loop_in_one_run_sell_once(tmp_path, filled):
    # A single pass hits both targets. A terminal IOC has no resting remainder
    # to keep the second loop from trying again at a different price.
    client = FakeKalshi(fill=filled)
    after, logs = _track(tmp_path, client, yes_bid=0.65)
    assert client.sent == [10]
    assert after.status == "open" and after.quantity == 10 - filled
    assert [trade.quantity for trade in logs] == ([filled] if filled else [])


def test_price_reversal_does_not_dispatch_two_sales_in_one_tracking_pass(tmp_path):
    from kalshi_toolbox.jobs.track import run_tracking

    class Reversal(FakeKalshi):
        async def get_market(self, ticker):
            self.yes_cents = 20 if self.sent else 65
            return await super().get_market(ticker)

    client = Reversal(fill=0)
    client.close = AsyncMock()

    async def go():
        db, _ = await _setup(tmp_path)
        with patch("kalshi_toolbox.jobs.track.KalshiClient", return_value=client):
            await run_tracking(db, live=True)
        assert (await db.get_position_by_market_id("PH-1")).quantity == 10
        assert not await db.get_all_trade_logs()

    asyncio.run(go())
    assert client.sent == [10]
