"""No cent of buying power or payout may depend on the caller's arithmetic settings."""

from datetime import timedelta
from decimal import Inexact, ROUND_CEILING, ROUND_DOWN, ROUND_HALF_EVEN, localcontext

import pytest

from kalshi_toolbox.sim import SimExchange
from tests.test_sim import T0, row

ORDER = {"ticker": "M-1", "side": "yes", "action": "buy"}


@pytest.mark.parametrize("require_depth", [False, True])
async def test_orderbook_never_rounds_a_subcent_bid_up(require_depth):
    exchange = SimExchange(require_depth=require_depth)
    quote = row(yes_bid=0.389, yes_ask=0.401, yes_ask_size_fp="4.00", yes_bid_size_fp="2.00")
    quote.update(no_bid=0.599, no_ask=0.611)
    exchange.load_day(T0, [quote])
    book = (await exchange.get_orderbook("M-1"))["orderbook_fp"]
    assert book["yes_dollars"][0][0] == "0.389"
    assert book["no_dollars"][0][0] == "0.599"


@pytest.mark.parametrize("rounding", [ROUND_CEILING, ROUND_DOWN, ROUND_HALF_EVEN])
@pytest.mark.parametrize("trap", [True, False])
async def test_never_round_a_bid_up_or_an_ask_down(rounding, trap):
    ex = SimExchange()
    ex.load_day(T0, [row(yes_bid=0.389, yes_ask=0.401)])
    with localcontext() as ctx:
        ctx.clear_flags()
        ctx.prec = 2
        ctx.rounding = rounding
        ctx.traps[Inexact] = trap
        await ex.place_order(**ORDER, count=10, yes_price=40)
        assert not ex.positions
        await ex.place_order(**ORDER, count=10, yes_price=41)
        assert ex.positions["M-1"]["mark_cents"] == 38
        assert ex.positions["M-1"]["cost_cents"] == 410
        await ex.place_order(**{**ORDER, "action": "sell"}, count=4, yes_price=39)
        assert ex.positions["M-1"]["count"] == 10
        assert ctx.prec == 2 and ctx.rounding == rounding
        assert not ctx.flags[Inexact]


async def test_size_at_a_different_level_is_never_available():
    ex = SimExchange(require_depth=True)
    quote = row(yes_ask_size_fp="9.00")
    quote["no_bid"] = 0.5999
    ex.load_day(T0, [quote])
    with localcontext() as ctx:
        ctx.prec = 2
        await ex.place_order(**ORDER, count=5, yes_price=40)
    assert not ex.positions
    assert ex.depth_missing == 1


@pytest.mark.parametrize("cents,count", [(41, 4_000_000), (20, 5_000_000), (2, 100_000_000)])
async def test_fee_cannot_overdraw_exact_reserve(cents, count):
    fee = (7 * count * cents * (100 - cents) + 9_999) // 10_000
    ex = SimExchange(cash=(count * cents + fee) / 100)
    ex.load_day(T0, [row(yes_bid=(cents - 1) / 100, yes_ask=cents / 100)])
    await ex.place_order(**ORDER, count=count, yes_price=cents)
    assert ex.positions["M-1"]["count"] == count
    assert ex.cash_cents == 0
    assert ex.fees_cents == fee


async def test_partial_sale_allocates_a_half_cent_exactly_then_keeps_the_remainder():
    ex = SimExchange()
    for day, price in enumerate([32, 33]):
        ex.load_day(T0 + timedelta(days=day), [row(yes_ask=price / 100, yes_bid=0.30, day=day)])
        await ex.place_order(**ORDER, count=5, yes_price=price)
    sale = {**ORDER, "action": "sell", "yes_price": 30}
    await ex.place_order(**sale, count=7)
    # 7/10 of 325 cents is exactly 227.5. Round ties to even on this lot.
    assert ex.closed[0]["cost"] == 2.28
    assert ex.positions["M-1"]["cost_cents"] == 97
    await ex.place_order(**sale, count=3)
    assert ex.closed[1]["cost"] == 0.97
    assert round(100 * sum(t["fee"] for t in ex.closed)) == ex.fees_cents
    assert round(100 * sum(t["pnl"] for t in ex.closed)) == ex.cash_cents - 100_000
