"""Exact fee and affordability checks for the whole-order planning model."""

from decimal import Decimal, Inexact, ROUND_UP, localcontext
from fractions import Fraction
from math import ceil

import pytest

import kalshi_toolbox.config.settings as config
from kalshi_toolbox.utils.edge_filter import EdgeFilter
from kalshi_toolbox.utils.fees import affordable_contracts, taker_fee, taker_fee_cents


@pytest.mark.parametrize("contracts", [1, 100, 100_000, 1_000_000, 4_000_000, 100_000_000])
def test_every_cent_price_agrees_with_exact_reserve(contracts):
    for cents in range(1, 100):
        price = Fraction(cents, 100)
        fee = ceil(7 * contracts * price * (1 - price))
        cash = contracts * cents + fee
        assert taker_fee(contracts, cents / 100) == fee / 100
        assert taker_fee_cents(contracts, cents) == fee
        assert affordable_contracts(cash, cents) == contracts
        assert affordable_contracts(cash - 1, cents) < contracts


@pytest.mark.parametrize("count,cents", [(0, 75), (12, 0), (8, 100)])
def test_no_integer_fee_for_zero_count_or_price_at_either_end(count, cents):
    assert taker_fee_cents(count, cents) == 0


@pytest.mark.parametrize("bad", [True, -1, 0.5, "10", 15.0, None])
def test_integer_fee_never_coerces_inputs(bad):
    with pytest.raises(ValueError):
        taker_fee_cents(bad, 25)
    with pytest.raises(ValueError):
        taker_fee_cents(10, bad)


def test_large_order_retains_integer_cents_or_refuses_lossy_dollar_output():
    count = 10**20 + 1
    assert taker_fee_cents(count, 50) == 175 * 10**18 + 2
    with pytest.raises(ValueError):
        taker_fee(count, 0.5)
    with pytest.raises(ValueError):
        taker_fee(10**400, 0.5)
    with pytest.raises(ValueError):
        taker_fee_cents(count, 101)


@pytest.mark.parametrize(
    "count,price,rate,expected",
    [
        (1, 0.5, 0.040000000001, 0.02),
        (1, 0.5, 0.04, 0.01),
        (1, 0.5, 0.039999999999, 0.01),
        (10.25, 0.000001, 0.07, 0.01),
        (0.01, 0.999999, 0.07, 0.01),
        (Decimal("0.01"), Decimal("0.999999"), Decimal("0.07"), 0.01),
        (Decimal("4.00"), Decimal("0.5000"), Decimal("0.07"), 0.07),
        (0, 0.5, 0.07, 0.0),
    ],
)
def test_fractional_price_count_and_custom_rate(count, price, rate, expected):
    with localcontext() as ctx:
        ctx.prec = 2
        ctx.traps[Inexact] = True
        assert taker_fee(count, price, rate) == expected


@pytest.mark.parametrize(
    "bad", [None, True, "0.5", [], float("inf"), Decimal("NaN"), Decimal("sNaN")]
)
@pytest.mark.parametrize("index", [0, 1, 2])
def test_nonnumeric_or_nonfinite_inputs_are_rejected(bad, index):
    args = [5, 0.5, 0.07]
    args[index] = bad
    with pytest.raises(ValueError):
        taker_fee(*args)


@pytest.mark.parametrize("forecast", [0.597499, 0.402501])
def test_decimal_rounding_cannot_relax_the_after_fee_cutoff(monkeypatch, forecast):
    monkeypatch.setattr(config, "min_trade_edge", 0.08)
    reference = EdgeFilter.calculate_edge(forecast, 0.5, 0.9, contracts=100)
    assert not reference.passes_filter
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = ROUND_UP
        assert EdgeFilter.calculate_edge(forecast, 0.5, 0.9, contracts=100) == reference


def test_a_repeating_fee_per_contract_cannot_break_the_decision():
    reference = EdgeFilter.calculate_edge(0.70, 0.5, 0.9, contracts=7)
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.traps[Inexact] = True
        assert EdgeFilter.calculate_edge(0.70, 0.5, 0.9, contracts=7) == reference
