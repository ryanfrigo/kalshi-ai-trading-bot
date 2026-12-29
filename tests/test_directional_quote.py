"""A directional preview must clear the same ask and debit checks by either route."""

from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.strategies.portfolio.immediate import _evaluate_immediate_trade
from kalshi_toolbox.strategies.portfolio.models import DirectionalActivity
from tests.test_strategies_unified_immediate import (
    Captured, FakeKalshi, alloc, db, make_opp, make_system, run, sane_settings, v2_market,
)


@pytest.fixture(params=["plan", "immediate"])
def preview(request, db):
    def check(mid, forecast, reply, *, ticker="MKT-1"):
        client = FakeKalshi(None)
        client.get_market = AsyncMock(return_value=reply)
        opp = make_opp(mid, forecast, market_id=ticker)
        activity = DirectionalActivity()
        with Captured() as capture:
            if request.param == "immediate":
                run(_evaluate_immediate_trade(opp, db, client, 1000, entries=activity))
            else:
                system = make_system(db, client, directional=300)
                run(system._execute_portfolio_allocations(alloc(ticker), [opp], entries=activity))
        assert not client.orders
        if not capture.execute.await_count:
            assert not activity.committed_cents
            return None
        capture.execute.assert_awaited_once()
        return capture.position, activity.committed_cents
    return check


def book(**changes):
    data = v2_market(0.49, 0.50, 0.50, 0.51)
    data["market"].update({"ticker": "MKT-1", **changes})
    return data


NO_60 = {"yes_bid_dollars": 0.40, "yes_ask_dollars": 0.41, "no_bid_dollars": 0.59, "no_ask_dollars": 0.60}


@pytest.mark.parametrize("mid, forecast, side, expected", [
    (0.40, 0.60, "YES", 57), (0.70, 0.30, "NO", 48),
])
def test_ten_point_boundary_on_either_side_keeps_the_fee_inside_thirty_dollars(
    preview, mid, forecast, side, expected,
):
    position, debit = preview(mid, forecast, book(**(NO_60 if side == "NO" else {})))
    assert position.side == side and position.quantity == expected
    price = 50 if side == "YES" else 60
    assert position.entry_price == price / 100
    assert debit == (expected * (10000 * price + 7 * price * (100 - price)) + 9999) // 10000
    assert debit <= 3000
    assert (expected + 1) * (10000 * price + 7 * price * (100 - price)) > 3000 * 10000


@pytest.mark.parametrize("mid, forecast, changes", [
    (0.4, 0.5999999999999999, {}),
    (0.7, 0.3000000000000001, NO_60),
    (0.4, 0.51, {}),
    (0.7, 0.41, {**NO_60, "no_ask_dollars": "0.5900", "yes_bid_dollars": "0.4100"}),
])
def test_one_point_equal_no_and_just_below_floor_never_pass(preview, mid, forecast, changes):
    assert preview(mid, forecast, book(**changes)) is None


@pytest.mark.parametrize("changes", [
    {"ticker": "OTHER"}, {"yes_ask_dollars": "0.4999"}, {"yes_ask": 43},
    {"yes_ask_size_fp": "56.99"}, {"yes_bid_dollars": 0.51}, {"no_ask_dollars": 0.49},
    {"error": "unavailable"}, {"status": "inactive"},
    {"close_time": "2001-01-01T12:00:00Z"}, {"close_time": None},
    {"close_time": "2099-01-01T04:05:00"}, {"close_time": "whenever"},
])
def test_preview_rejects_the_same_unusable_quote_as_dispatch(preview, changes):
    assert preview(0.40, 0.70, book(**changes)) is None


def test_omitted_or_conflicting_market_identity_cannot_price_a_preview(preview):
    quote = book()
    del quote["market"]["ticker"]
    assert preview(0.4, 0.7, quote) is None
    assert preview(0.4, 0.7, {**book(), "ticker": "OTHER"}) is None


def test_smallest_budget_must_cover_the_estimated_fee():
    from kalshi_toolbox.strategies.portfolio.directional_quote import directional_quote

    args = dict(ticker="MKT-1", side="YES", yes_forecast=0.60)
    with pytest.raises(ValueError, match="estimated fee"):
        directional_quote(book(), **args, budget_dollars=0.51)
    quote = directional_quote(book(yes_ask_size_fp="1.00"), **args, budget_dollars=0.52)
    assert (quote.limit_cents, quote.quantity, quote.estimated_debit_cents) == (50, 1, 52)


@pytest.mark.parametrize("side", ["YES", "NO"])
def test_each_cent_uses_the_same_gross_floor_without_rounding(side):
    from kalshi_toolbox.strategies.portfolio.directional_quote import clears_margin

    for cents in range(1, 91):
        yes_price = (cents if side == "YES" else 100 - cents) / 100
        threshold = cents + 10 if side == "YES" else 90 - cents
        assert clears_margin(threshold / 100, side, yes_price)
        under = threshold * 100 + (-1 if side == "YES" else 1)
        assert not clears_margin(under / 10000, side, yes_price)


@pytest.mark.parametrize("bad", [None, True, "0.70", -1, 1.01, float("nan"), float("inf")])
def test_malformed_forecasts_never_make_a_quote(bad):
    from kalshi_toolbox.strategies.portfolio.directional_quote import directional_quote

    with pytest.raises(ValueError):
        directional_quote(book(), ticker="MKT-1", side="YES", yes_forecast=bad, budget_dollars=10)


def stop_book(side, bid, ask):
    """A quote whose held side has this bid and ask, in cents."""
    held, other = (bid, ask), (100 - ask, 100 - bid)
    yes, no = (held, other) if side == "YES" else (other, held)
    return book(yes_bid_dollars=f"{yes[0] / 100:.2f}", yes_ask_dollars=f"{yes[1] / 100:.2f}",
                no_bid_dollars=f"{no[0] / 100:.2f}", no_ask_dollars=f"{no[1] / 100:.2f}")


@pytest.mark.parametrize("side", ["YES", "NO"])
@pytest.mark.parametrize("bid, ask, traded", [
    (49, 50, True), (48, 50, True), (46, 50, False), (40, 50, False),
    (20, 21, True), (19, 21, False), (0, 50, False),
])
def test_entry_requires_a_bid_above_the_first_tracking_stop(preview, side, bid, ask, traded):
    from kalshi_toolbox.jobs.track import should_exit_position

    mid, forecast = (ask / 100, ask / 100 + 0.25) if side == "YES" else (1 - ask / 100, 0.75 - ask / 100)
    result = preview(mid, forecast, stop_book(side, bid, ask))
    assert (result is not None) is traded
    if traded:
        prices = (bid / 100, None) if side == "YES" else (None, bid / 100)
        assert run(should_exit_position(result[0], *prices, "active"))[0] is False


def test_no_entry_uses_the_tighter_stop_that_tracking_recomputes(db):
    """Volatility 0.5 stores a NO stop of 45c. Tracking ignores it and uses 46c."""
    opp = make_opp(0.50, 0.25)
    opp.volatility = 0.5
    opp.confidence = 0.7
    client = FakeKalshi(stop_book("NO", 46, 50))
    with Captured() as capture:
        run(_evaluate_immediate_trade(opp, db, client, 1000))
    capture.execute.assert_not_awaited()


@pytest.mark.parametrize("side", ["YES", "NO"])
def test_subpenny_bid_within_one_cent_of_the_stop_is_not_an_entry(side):
    """A 2.1c bid under a 3c entry is a 30% loss, past the 15% stop order job."""
    from kalshi_toolbox.strategies.portfolio.immediate import clears_exit_stop
    from kalshi_toolbox.utils.database import Position
    from datetime import datetime

    leg, other = ("yes", "no") if side == "YES" else ("no", "yes")
    reply = {"market": {"ticker": "MKT-1", "status": "active",
                        f"{leg}_bid_dollars": "0.0210", f"{other}_bid_dollars": "0.9700"}}
    position = Position(market_id="MKT-1", side=side, entry_price=0.03, quantity=1,
                        timestamp=datetime.now(), stop_loss_price=0.02)
    assert run(clears_exit_stop(position, reply)) is False
    reply["market"][f"{leg}_bid_dollars"] = "0.0300"
    assert run(clears_exit_stop(position, reply)) is True
    del reply["market"][f"{leg}_bid_dollars"]
    assert run(clears_exit_stop(position, reply)) is False
