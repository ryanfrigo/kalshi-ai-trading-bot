"""Offline ladder checked independently in integer microdollars."""

from decimal import Decimal, localcontext
from random import Random

import pytest


def quote(**edits):
    from kalshi_toolbox.utils.depth import demo_book, review_depth

    return review_depth(
        demo_book(), **{"side": "yes", "contracts": "10", "limit": "0.4300", **edits}
    )


def test_demo_counts_only_visible_quantity_and_charges_the_walk():
    r = quote()
    assert r["stop"] == "limit" and (r["filled"], r["remaining"]) == ("6.50", "3.50")
    assert r["notional_dollars"] == "2.731125"
    assert r["price_impact_dollars"] == "0.121375"
    assert r["best_ask_dollars"] == "0.4015"
    assert [row["taken"] for row in r["levels"]] == ["1.25", "2.00", "3.25", "0.00", "0.00"]
    assert quote(limit="0.4500")["stop"] == "complete"
    assert quote(contracts="80", limit="0.99")["stop"] == "depth"
    assert quote(side="no", limit="0.6150")["filled"] == "3.25"


def test_partial_fraction_limit_does_not_round_price_or_count():
    result = quote(contracts="1.26", limit="0.4175")
    assert result["filled"] == "1.26" and result["levels"][1]["taken"] == "0.01"
    assert quote(limit="0.4014")["filled"] == "0.00"
    assert quote(limit="0.4015")["filled"] == "1.25"
    assert quote(limit="0.4174")["filled"] == "1.25"


@pytest.mark.parametrize("empty", [True, False])
def test_zero_fill_has_no_cost_average_or_break_even(empty):
    from kalshi_toolbox.utils.depth import review_depth, demo_book

    book = demo_book()
    if empty:
        book["orderbook_fp"]["no_dollars"] = []
    r = review_depth(book, side="yes", contracts="1", limit="0.2")
    assert r["stop"] == ("empty" if empty else "limit")
    assert r["filled"] == "0.00" and r["remaining"] == "1.00"
    assert r["average_dollars"] is None
    for grid in r["precision"].values():
        assert grid["break_even_pct"] is None and grid["cash_dollars"] == "0.000000"


def money(micros):
    return f"{Decimal(micros)/1000000:.6f}"


def integer_model(fills, grid, multiplier):
    """Integer prices in 1/10,000 dollar and size in 1/100 contract units."""
    carry = total = trade = adjustment = refund = 0
    for price, qty in fills:
        value = price * qty
        # 7 / 100 * q / 100 * price / 10000 * complement / 10000 * 1e6
        fee = -(-7 * qty * price * (10000 - price) * multiplier // 100000000)
        extra = (-(value + fee)) % grid
        carry += extra
        rebate = min(carry // grid, (fee + extra) // grid) * grid
        carry -= rebate
        total += value + fee + extra - rebate
        trade += fee
        adjustment += extra
        refund += rebate
    return total, trade, adjustment, refund, carry


def test_many_fractional_ladders_match_integer_arithmetic_and_fee_carry():
    from kalshi_toolbox.utils.depth import review_depth

    rng = Random(419)
    rebates = 0
    for _ in range(500):
        offers = [(p, rng.randint(1, 800)) for p in sorted(rng.sample(range(1, 10000), 10))]
        side = rng.choice(("yes", "no"))
        book = {"yes_dollars": [], "no_dollars": []}
        book["no_dollars" if side == "yes" else "yes_dollars"] = [
            [f"{(10000-price)/10000:.4f}", f"{units/100:.2f}"] for price, units in reversed(offers)
        ]
        cap = rng.randrange(1, 10000)
        m = rng.choice((0, 10, 25, 50, 75, 100, 125, 200))
        order = rng.randint(1, 5000)
        r = review_depth(
            {"orderbook_fp": book},
            side=side,
            contracts=f"{order/100:.2f}",
            limit=f"{cap/10000:.4f}",
            multiplier=f"{m/100:.2f}",
        )
        covered = 0
        fills = []
        for p, n in offers:
            if p <= cap and covered < order:
                taken = min(order - covered, n)
                fills.append((p, taken))
                covered += taken
        assert r["filled"] == f"{covered/100:.2f}"
        assert r["remaining"] == f"{(order-covered)/100:.2f}"
        principal = sum(p * n for p, n in fills)
        assert r["notional_dollars"] == money(principal)
        assert r["price_impact_dollars"] == money(principal - offers[0][0] * covered)
        for name, step in (("direct", 100), ("non_direct", 10000)):
            total, fee, extra, rebate, carry = integer_model(fills, step, m)
            rebates += bool(rebate)
            grid = r["precision"][name]
            assert grid["trade_fee_dollars"] == money(fee)
            assert grid["rounding_dollars"] == money(extra)
            assert grid["rebate_dollars"] == money(rebate)
            assert grid["carry_dollars"] == money(carry)
            assert grid["fee_dollars"] == money(total - principal)
            assert grid["cash_dollars"] == money(total)
            assert grid["loss_dollars"] == money(-total)
            assert grid["win_dollars"] == money(covered * 10000 - total)
            assert total % step == 0 and total >= principal
            if covered:
                assert grid["break_even_pct"] == f"{-(-total//covered)/100:.2f}"
    assert rebates > 100


def test_carry_cannot_make_an_individual_fill_fee_negative():
    from kalshi_toolbox.utils.depth import review_depth

    book = {
        "orderbook_fp": {
            "yes_dollars": [],
            "no_dollars": [["0.6970", "1"], ["0.7900", "1"], ["0.8990", "1"]],
        }
    }
    # Simulate no trade fee. Rounding at each price cannot produce a net credit.
    result = review_depth(book, side="yes", contracts="3", limit="0.50", multiplier="0")
    gross = result["precision"]["non_direct"]
    assert gross["trade_fee_dollars"] == "0.000000"
    assert gross["rebate_dollars"] == "0.000000"
    assert Decimal(gross["carry_dollars"]) > Decimal("0.01")


@pytest.mark.parametrize(
    "change",
    [
        {"side": "BUY"},
        {"side": None},
        {"contracts": "0"},
        {"contracts": "2.333"},
        {"limit": "1.0"},
        {"limit": "0.00001"},
        {"limit": 0.42},
        {"limit": "NaN"},
        {"multiplier": "-1"},
        {"multiplier": "1e3"},
        {"contracts": True},
        {"multiplier": False},
    ],
)
def test_refuse_bad_inputs(change):
    with pytest.raises(ValueError):
        quote(**change)


def test_host_rounding_cannot_change_amounts():
    expected = quote()
    with localcontext(prec=2):
        assert quote() == expected
