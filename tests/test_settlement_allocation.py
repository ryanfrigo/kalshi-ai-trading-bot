"""Synthetic checks for shared-market attribution and order-independent cash allocation."""
from decimal import Context, Inexact, ROUND_CEILING, ROUND_DOWN, localcontext
from fractions import Fraction
from itertools import permutations
from random import Random

import pytest

from kalshi_toolbox.agent.attribution import review_sources
from kalshi_toolbox.agent.learnings import reconcile_outcomes
from kalshi_toolbox.agent.order_terms import apply_terminal
from tests.test_attribution import DECISION, FILL
from tests.test_shared_settlements import BUY, RAW, SETTLED
from tests.test_terminal_fills import decision, order


def test_part_of_a_contract_over_the_limit_is_still_a_conflict():
    fills = [FILL, dict(FILL, fill_id="another", count_fp="0.26")]
    with localcontext(Context()) as ctx:
        ctx.prec = 1
        ctx.rounding = ROUND_DOWN
        result = review_sources(fills, [DECISION], [])
        assert result["observed"] == ["conflict"] and result["review_required"]
        assert not ctx.flags[Inexact]


def cash_by_id(buys, settlement):
    records, count = reconcile_outcomes(buys, [settlement])
    assert count == len(buys)
    assert reconcile_outcomes(records, [settlement]) == (records, 0)
    return {r["order_id"]: Fraction(str(r["outcome"]["pnl"])) for r in records}


@pytest.mark.parametrize("won", [True, False])
def test_permutations_tie_break_by_order_id_without_moving_cash_between_lots(won):
    buys = [dict(BUY, order_id=oid, count=1) for oid in ("a", "b", "c")]
    settlement = dict(
        RAW,
        yes_count_fp="3",
        yes_total_cost_dollars="0.75",
        fee_cost="0.000001",
        market_result="yes" if won else "no",
        revenue_dollars="3" if won else "0",
    )
    expected = Fraction(3 if won else -1, 4)
    for rows in permutations(buys):
        assert cash_by_id(list(rows), settlement) == {
            "a": expected,
            "b": expected,
            "c": expected - Fraction(1, 10**6),
        }


def test_many_nearly_flat_buys_do_not_charge_all_rounding_to_one_order():
    buys = [dict(BUY, order_id=f"example-{i}", price=0.99, count=0.01) for i in range(127)]
    settlement = dict(
        RAW,
        yes_count_fp="1.27",
        yes_total_cost_dollars="1.257300",
        fee_cost="0.012827",
        revenue_dollars="1.27",
    )
    amounts = cash_by_id(buys, settlement)
    assert set(amounts.values()) == {Fraction(-1, 10**6)}


def test_repeating_price_uses_actual_receipt_cost_even_for_a_large_aggregate():
    size = 300_000_000
    row = decision(order_type="limit", count=size)
    receipt = order(
        initial_count_fp=str(size),
        fill_count_fp=str(size),
        status="executed",
        yes_price_dollars="0.4000",
        no_price_dollars="0.6000",
        maker_fill_cost_dollars="0",
        taker_fill_cost_dollars="110000000.00",
    )
    saved, _ = apply_terminal(row, receipt, pending=False)
    settlement = dict(
        RAW,
        ticker=row["ticker"],
        yes_count_fp=str(size),
        revenue_dollars=str(size),
        yes_total_cost_dollars="110000000.00",
        fee_cost="1.01",
    )
    assert cash_by_id([saved], settlement) == {"ord": Fraction(18_999_999_899, 100)}


@pytest.mark.parametrize(
    "bad",
    [
        {"fee": 0.025001},
        {"revenue": 250},
        {"won": False},
        {"pnl": 1.849999},
        {"pnl": "1e+99999999"},
        {"fee": None},
        {"mixed_sides": 0},
        {"fee": "0.02_5"},
        {"revenue": "2.5 "},
        {"revenue": True},
    ],
)
def test_inconsistent_normalized_amounts_do_not_earn_an_outcome(bad):
    assert reconcile_outcomes([BUY], [dict(SETTLED, **bad)]) == ([BUY], 0)


def test_random_lots_stay_within_one_microdollar_of_the_exact_share():
    rng = Random(257)
    for _ in range(100):
        sizes = [rng.randrange(1, 200) for _ in range(rng.randrange(2, 32))]
        cents = [rng.randrange(1, 99) for _ in sizes]
        cost = sum(qty * price for qty, price in zip(sizes, cents))
        quantity = sum(sizes)
        fees = rng.randrange(0, quantity * 20)
        revenue = quantity * rng.choice([0, 1])
        settlement = dict(
            RAW,
            yes_count_fp=f"{quantity / 100:.2f}",
            yes_total_cost_dollars=f"{cost / 10000:.4f}",
            fee_cost=f"{fees / 10**6:.6f}",
            revenue_dollars=f"{revenue / 100:.2f}",
            market_result="yes" if revenue else "no",
        )
        buys = [
            dict(BUY, count=q / 100, price=p / 100, order_id=f"order-{i}")
            for i, (q, p) in enumerate(zip(sizes, cents))
        ]
        with localcontext(Context()) as ctx:
            ctx.prec = rng.randrange(1, 6)
            ctx.rounding = ROUND_CEILING
            ctx.traps[Inexact] = True
            amounts = cash_by_id(buys, settlement)
            rng.shuffle(buys)
            assert cash_by_id(buys, settlement) == amounts
            assert not ctx.flags[Inexact]
        micro = {key: value * 10**6 for key, value in amounts.items()}
        assert sum(micro.values()) == revenue * 10000 - cost * 100 - fees
        for i, (q, p) in enumerate(zip(sizes, cents)):
            exact = Fraction((revenue * 10000 - fees) * q, quantity) - q * p * 100
            allocated = micro[f"order-{i}"]
            assert allocated.denominator == 1
            assert abs(exact - allocated) < 1
