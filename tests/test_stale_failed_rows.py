"""Stale failed-buy rows: open live=0 rows older than 10 minutes are reconciled.

The pass is GET-only. A flat exchange voids the row; a holding or resting order
leaves it open with one ERROR line; a read failure leaves it open. The client
is a real KalshiClient with its HTTP layer replaced by a recorder, so the
"no non-GET request" check runs against the real get_positions/get_orders.
"""
import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.jobs.execute import _read_ticker_state, reconcile_stale_failed_rows
from kalshi_toolbox.utils.database import DatabaseManager, Position

from tests.test_strategies_unified_immediate import make_system, FakeKalshi, legacy_market


def run(coro):
    return asyncio.run(coro)


class Exchange:
    """Recording stand-in for KalshiClient._make_authenticated_request."""

    def __init__(self, positions=None, orders=None, fail_on=None):
        self.positions = positions or []
        self.orders = orders or []
        self.fail_on = fail_on
        self.requests = []

    async def __call__(self, method, path, **kw):
        self.requests.append((method, path))
        if self.fail_on and self.fail_on in path:
            raise RuntimeError("503")
        if path.endswith("/portfolio/positions"):
            return {"market_positions": self.positions, "cursor": ""}
        if path.endswith("/portfolio/orders"):
            return {"orders": self.orders, "cursor": ""}
        raise AssertionError(f"unexpected request {method} {path}")


def client(ex):
    c = object.__new__(KalshiClient)  # no credentials, no network
    c._make_authenticated_request = ex
    return c


@pytest.fixture
def db(tmp_path):
    d = DatabaseManager(db_path=str(tmp_path / "t.db"))
    run(d.initialize())
    return d


def add_row(db, age_min, market_id="MKT-1", side="YES"):
    pos = Position(market_id=market_id, side=side, entry_price=0.4, quantity=5,
                   timestamp=datetime.now() - timedelta(minutes=age_min))
    return run(db.add_position(pos))


def status(db, pid):
    import sqlite3
    c = sqlite3.connect(db.db_path)
    try:
        return c.execute("SELECT status, live FROM positions WHERE id=?", (pid,)).fetchone()
    finally:
        c.close()


def test_flat_exchange_voids_old_row(db):
    pid = add_row(db, 11)
    ex = Exchange()
    assert run(reconcile_stale_failed_rows(db, client(ex))) == 1
    assert status(db, pid) == ("voided", 0)


def test_held_is_left_open_and_logged(db):
    pid = add_row(db, 11, side="YES")
    ex = Exchange(positions=[{"ticker": "MKT-1", "position_fp": "7.00"}])
    log = MagicMock()
    with patch("kalshi_toolbox.jobs.execute.get_trading_logger", return_value=log):
        assert run(reconcile_stale_failed_rows(db, client(ex))) == 0
    assert status(db, pid) == ("open", 0)  # not voided, not adopted as live
    errs = [c.args[0] for c in log.error.call_args_list if "NOT RECONCILED" in c.args[0]]
    assert len(errs) == 1
    assert "MKT-1" in errs[0] and "side=YES" in errs[0] and "held=7" in errs[0]


def test_resting_order_is_left_open_and_logged(db):
    pid = add_row(db, 30, side="NO")
    ex = Exchange(orders=[{"ticker": "MKT-1", "outcome_side": "no", "remaining_count_fp": "4.00"}])
    log = MagicMock()
    with patch("kalshi_toolbox.jobs.execute.get_trading_logger", return_value=log):
        run(reconcile_stale_failed_rows(db, client(ex)))
    assert status(db, pid) == ("open", 0)
    errs = [c.args[0] for c in log.error.call_args_list if "NOT RECONCILED" in c.args[0]]
    assert len(errs) == 1 and "side=NO" in errs[0] and "resting_qty=4" in errs[0]


@pytest.mark.parametrize("fail_on", ["/portfolio/positions", "/portfolio/orders"])
def test_read_error_leaves_row_open(db, fail_on):
    pid = add_row(db, 11)
    assert run(reconcile_stale_failed_rows(db, client(Exchange(fail_on=fail_on)))) == 0
    assert status(db, pid) == ("open", 0)


def test_younger_than_ten_minutes_untouched(db):
    pid = add_row(db, 5)
    ex = Exchange()
    assert run(reconcile_stale_failed_rows(db, client(ex))) == 0
    assert status(db, pid) == ("open", 0)
    assert ex.requests == []  # not even read


def test_live_rows_untouched(db):
    pid = add_row(db, 60)
    run(db.update_position_to_live(pid, 0.4))
    ex = Exchange()
    run(reconcile_stale_failed_rows(db, client(ex)))
    assert status(db, pid) == ("open", 1)


@pytest.mark.parametrize("rows", [
    # one YES held + one NO flat
    [{"ticker": "MKT-1", "position_fp": "7.00"}, {"ticker": "MKT-1", "position_fp": "0.00"}],
    # first row flat, only the second holds
    [{"ticker": "MKT-1", "position_fp": "0.00"}, {"ticker": "MKT-1", "position_fp": "-3.00"}],
    # both flat: still several rows for one ticker, so unknown, not flat
    [{"ticker": "MKT-1", "position_fp": "0.00"}, {"ticker": "MKT-1", "position_fp": "0.00"}],
])
def test_two_position_rows_on_one_ticker_are_not_flat(db, rows):
    pid = add_row(db, 11)
    ex = Exchange(positions=rows)
    log = MagicMock()
    assert run(_read_ticker_state(client(ex), "MKT-1", log)) is None  # unknown, never flat
    assert run(reconcile_stale_failed_rows(db, client(ex))) == 0
    assert status(db, pid) == ("open", 0)  # left alone, not voided, not marked live


def test_wrong_position_ticker_leaves_the_reservation_alone(db):
    pid = add_row(db, 11)
    ex = Exchange(positions=[{"ticker": "OTHER", "position_fp": "9.00"}])
    assert run(reconcile_stale_failed_rows(db, client(ex))) == 0
    assert status(db, pid) == ("open", 0)


def test_zero_non_get_requests_on_every_path(db):
    add_row(db, 11, market_id="A")
    add_row(db, 11, market_id="B")
    add_row(db, 11, market_id="C")
    ex = Exchange(positions=[{"ticker": "B", "position_fp": "-2.00"}])
    run(reconcile_stale_failed_rows(db, client(ex)))
    ex2 = Exchange(fail_on="/portfolio/orders")
    run(reconcile_stale_failed_rows(db, client(ex2)))
    assert ex.requests and ex2.requests
    assert all(m == "GET" for m, _ in ex.requests + ex2.requests)


@pytest.mark.parametrize("live", [True, False])
def test_unified_cycle_reserves_exchange_reconciliation_for_live_runs(db, monkeypatch, live):
    from kalshi_toolbox.config.settings import settings

    monkeypatch.setattr(settings.trading, "live_trading_enabled", live)
    monkeypatch.setattr(settings.trading, "paper_trading_mode", not live)
    s = make_system(db, FakeKalshi(legacy_market(40, 60)))
    with patch("kalshi_toolbox.jobs.execute.reconcile_stale_failed_rows", AsyncMock(return_value=0)) as m, \
         patch("kalshi_toolbox.utils.position_limits.PositionLimitsManager",
               side_effect=RuntimeError("stop here")):
        run(s.execute_unified_trading_strategy())
    assert m.await_count == int(live)


class RawExchange:
    """Returns the given raw bodies, so malformed responses can be fed in."""

    def __init__(self, positions_body, orders_body=None):
        self.positions_body = positions_body
        self.orders_body = {"orders": [], "cursor": ""} if orders_body is None else orders_body
        self.requests = []

    async def __call__(self, method, path, **kw):
        self.requests.append((method, path))
        if path.endswith("/portfolio/positions"):
            return self.positions_body
        if path.endswith("/portfolio/orders"):
            return self.orders_body
        raise AssertionError(f"unexpected request {method} {path}")


def _unknown_and_left_open(db, ex):
    pid = add_row(db, 11)
    assert run(_read_ticker_state(client(ex), "MKT-1", MagicMock())) is None
    assert run(reconcile_stale_failed_rows(db, client(ex))) == 0
    assert status(db, pid) == ("open", 0)


@pytest.mark.parametrize("positions_body", [
    {"market_positions": None}, {"market_positions": "x"}, {}, [], None,
])
def test_unreadable_positions_response_is_unknown(db, positions_body):
    _unknown_and_left_open(db, RawExchange(positions_body))


@pytest.mark.parametrize("orders_body", [
    {"orders": None}, {"orders": {}}, {}, ["x"],
])
def test_unreadable_orders_response_is_unknown(db, orders_body):
    _unknown_and_left_open(db, RawExchange({"market_positions": [], "cursor": ""}, orders_body))


@pytest.mark.parametrize("fp", ["nan", "inf", "-inf"])
def test_non_finite_position_is_unknown(db, fp):
    _unknown_and_left_open(db, Exchange(positions=[{"ticker": "MKT-1", "position_fp": fp}]))


def _orders(n, ticker="MKT-1"):
    return [{"ticker": ticker, "remaining_count_fp": "1.00"} for _ in range(n)]


@pytest.mark.parametrize("count", [0, 1, 99, 100])
def test_orders_page_with_a_cursor_is_unknown(db, count):
    _unknown_and_left_open(
        db, RawExchange({"market_positions": [], "cursor": ""}, {"orders": _orders(count), "cursor": "next"}))


@pytest.mark.parametrize("body", [
    {"orders": _orders(99), "cursor": ""},
    {"orders": _orders(100), "cursor": ""},     # no cursor: last page
])
def test_short_or_last_orders_page_is_read(body):
    ex = RawExchange({"market_positions": [], "cursor": ""}, body)
    n = len(body["orders"])
    assert run(_read_ticker_state(client(ex), "MKT-1", MagicMock())) == (0.0, n, float(n))


def test_wrong_order_ticker_blocks_cleanup(db):
    pid = add_row(db, 11)
    ex = Exchange(orders=[{"ticker": "OTHER", "remaining_count_fp": "5.00"}])
    assert run(_read_ticker_state(client(ex), "MKT-1", MagicMock())) is None
    assert run(reconcile_stale_failed_rows(db, client(ex))) == 0
    assert status(db, pid) == ("open", 0)


@pytest.mark.parametrize("order, qty", [
    ({"ticker": "MKT-1", "remaining_count_fp": "4.00"}, 4.0),
    ({"ticker": "MKT-1", "remaining_count_fp": "junk", "remaining_count": 3}, None),
    ({"ticker": "MKT-1", "remaining_count": 2}, 2.0),
    ({"ticker": "MKT-1"}, None),
    ("garbage", None),
])
def test_unreadable_orders_are_unknown_and_valid_orders_are_counted(db, order, qty):
    pid = add_row(db, 11)
    ex = Exchange(orders=[order])
    expected = None if qty is None else (0.0, 1, qty)
    assert run(_read_ticker_state(client(ex), "MKT-1", MagicMock())) == expected
    assert run(reconcile_stale_failed_rows(db, client(ex))) == 0
    assert status(db, pid) == ("open", 0)


def test_one_row_that_fails_to_void_does_not_stop_the_others(db):
    bad, good = add_row(db, 11, market_id="MKT-1"), add_row(db, 11, market_id="MKT-2")
    real = db.void_stale_entry

    async def flaky(position):
        if position.id == bad:
            raise RuntimeError("db locked")
        return await real(position)

    db.void_stale_entry = flaky
    assert run(reconcile_stale_failed_rows(db, client(Exchange()))) == 1
    assert status(db, bad) == ("open", 0)
    assert status(db, good) == ("voided", 0)
