"""Independent checks for the offline comparison of partial and separate buys."""

import json
import os
import subprocess
import sys
from decimal import Decimal, Inexact, localcontext
from pathlib import Path
from random import Random

import pytest

from kalshi_toolbox.agent.fill_costs import compare, main
from kalshi_toolbox.utils.depth import demo_book, review_depth
from kalshi_toolbox.utils.fee_rounding import BuyFees

FILL = {"contracts": "1.00", "price_usd": "0.40", "role": "taker", "multiplier": "1"}


def test_same_ten_fills_on_one_order_or_ten_new_orders():
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.traps[Inexact] = True
        report = compare({"fills": [FILL] * 10})
        assert ctx.prec == 3 and ctx.traps[Inexact]
    assert report["source"] == "scenario"
    assert report["notional_dollars"] == "4.000000"
    assert report["contracts"] == "10.00"
    assert report["fills"] == 10
    cent = report["precision"]["non_direct"]
    shared = cent["one_order"]
    assert shared["trade_fee_dollars"] == "0.168000"
    assert shared["rounding_dollars"] == "0.032000"
    assert shared["rebate_dollars"] == "0.030000"
    assert shared["carry_dollars"] == "0.002000"
    assert shared["fee_dollars"] == "0.170000"
    assert shared["cash_dollars"] == "4.170000"
    assert shared["break_even_pct"] == "41.70"
    assert cent["separate_orders"]["cash_dollars"] == "4.200000"
    assert cent["separate_orders"]["fee_dollars"] == "0.200000"
    assert cent["separate_orders"]["break_even_pct"] == "42.00"
    assert cent["extra_cost_dollars"] == "0.030000"
    direct = report["precision"]["direct"]
    assert direct["one_order"]["fee_dollars"] == "0.168000"
    assert direct["extra_cost_dollars"] == "0.000000"


def test_non_direct_rounding_example_and_cap():
    # https://docs.kalshi.com/getting_started/fee_rounding
    ledger = BuyFees(Decimal("0.01"))
    ledger.add_buy(Decimal("0.055"), Decimal("0.003639"))
    result = ledger.comparison(Decimal("0.055"), Decimal("0.1"))
    assert result["one_order"]["rounding_dollars"] == "0.001361"
    assert result["one_order"]["fee_dollars"] == "0.005000"
    assert result["one_order"]["cash_dollars"] == "0.060000"
    assert "carry_dollars" not in result["separate_orders"]


def test_ten_thousand_fills_do_not_lose_small_amounts():
    tiny = dict(FILL, contracts="0.01", price_usd="0.0001")
    case = compare({"fills": [tiny] * 10000})
    assert case["contracts"] == "100.00" and case["notional_dollars"] == "0.010000"
    # Each fill pays a 1 microdollar trade fee and costs 1 microdollar.
    # A whole-grid rebate would make its net fee negative.
    assert case["precision"]["direct"]["one_order"]["cash_dollars"] == "1.000000"
    assert case["precision"]["non_direct"]["extra_cost_dollars"] == "0.000000"


def test_depth_and_a_list_of_its_fills_use_the_same_costs():
    quote = review_depth(demo_book(), side="yes", contracts="10", limit="0.45")
    fills = [
        dict(FILL, contracts=row["taken"], price_usd=row["ask_dollars"])
        for row in quote["levels"]
        if row["taken"] != "0.00"
    ]
    report = compare({"fills": fills})
    for key in ("direct", "non_direct"):
        assert report["precision"][key]["one_order"] == quote["precision"][key]


def test_rounding_carries_across_a_change_in_role_and_never_goes_negative():
    # On the cent grid three tiny fee-free maker fills cannot claim a full cent.
    rows = [dict(FILL, role="maker", price_usd="0.1201", multiplier="0")] * 3
    held = compare({"fills": rows})["precision"]["non_direct"]
    assert held["one_order"]["carry_dollars"] == "0.029700"
    assert held["extra_cost_dollars"] == "0.000000"
    # A taker leaves $0.00853 of excess rounding. A paid maker's $0.0058
    # crosses the rebate threshold and the second fee stops at zero.
    cross = [dict(FILL, price_usd="0.30", contracts="0.10"), dict(FILL, role="maker")]
    result = compare({"fills": cross})["precision"]["non_direct"]
    assert result["extra_cost_dollars"] == "0.010000"
    assert result["one_order"]["fee_dollars"] == "0.010000"


def _fixed(n, digits):
    return f"{n // 10**digits}.{n % 10**digits:0{digits}d}"


def test_mixed_fractional_inputs_match_independent_integer_accounting():
    rng = Random(128)
    for _ in range(130):
        rows, principal, units = [], 0, 0
        totals = {100: [0, 0, 0], 10000: [0, 0, 0]}
        for _ in range(rng.randint(1, 20)):
            price, size = rng.randint(1, 9999), rng.randint(1, 999)
            role = rng.choice(("maker", "taker"))
            factor = rng.choice((0, 10, 75, 100, 150, 200))
            rows.append(
                dict(
                    contracts=_fixed(size, 2),
                    price_usd=_fixed(price, 4),
                    role=role,
                    multiplier=_fixed(factor, 2),
                )
            )
            rate = 700 if role == "taker" else 175
            units += size
            cost = price * size
            principal += cost
            fee = -(-rate * factor * size * price * (10000 - price) // 10**10)
            for step, state in totals.items():
                extra = (-(cost + fee)) % step
                state[0] += fee + extra
                state[1] += extra
                refund = min(state[1] // step, (fee + extra) // step) * step
                state[1] -= refund
                state[2] += refund
        result = compare({"fills": rows})
        for name, step in (("direct", 100), ("non_direct", 10000)):
            gross, carry, rebate = totals[step]
            amounts = result["precision"][name]
            assert amounts["one_order"]["carry_dollars"] == _fixed(carry, 6)
            assert amounts["extra_cost_dollars"] == _fixed(rebate, 6)
            for case, fees in (("one_order", gross - rebate), ("separate_orders", gross)):
                assert amounts[case]["fee_dollars"] == _fixed(fees, 6)
                assert amounts[case]["cash_dollars"] == _fixed(principal + fees, 6)
                assert amounts[case]["break_even_pct"] == _fixed(-(-(principal + fees) // units), 2)


@pytest.mark.parametrize(
    "change",
    [{"price_usd": x} for x in ("0", "1", ".9", "0.40001", "0.1 ", "1e-4", "NaN", 0.5, True, None)]
    + [{"contracts": x} for x in ("0", "-1", "1.001", " 9", False, 1, None)]
    + [{"multiplier": x} for x in ("-1", "0.0000001", True, 1, None)]
    + [{"role": x} for x in ("Maker", "buy", None)]
    + [{"order_id": "private-marker"}],
)
def test_bad_fill_invalidates_the_entire_example(change):
    with pytest.raises(ValueError):
        compare({"fills": [FILL, dict(FILL, **change)]})


def test_no_implicit_rates_or_identity_fields():
    with pytest.raises(ValueError):
        compare({"fills": [dict(FILL, role=[])]})
    for arg in (None, {}, {"fills": []}, {"fills": [FILL] * 10001}, {"fills": [FILL], "id": "x"}):
        with pytest.raises(ValueError):
            compare(arg)
    for field in FILL:
        with pytest.raises(ValueError):
            compare({"fills": [{k: v for k, v in FILL.items() if k != field}]})


def run(root, options, data=b""):
    return subprocess.run(
        [sys.executable, "-BS", "-m", "kalshi_toolbox.agent.fill_costs", *options],
        cwd=root,
        env={
            "PATH": os.defpath,
            "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
            "HOME": str(root),
        },
        capture_output=True,
        input=data,
        timeout=8,
    )


def test_demo_and_json_are_explicit_and_offline(tmp_path):
    demo = run(tmp_path, ["--demo", "--json"], b"private-marker")
    assert demo.returncode == 0 and not demo.stderr
    assert json.loads(demo.stdout) == dict(compare({"fills": [FILL] * 10}), source="fictional")
    text = run(tmp_path, ["--demo"])
    assert text.returncode == 0 and b"0.030000" in text.stdout
    assert b"41.70%" in text.stdout and b"42.00%" in text.stdout
    assert b"41.68%" in text.stdout
    data = {"fills": [dict(FILL, price_usd="0.2915", contracts="1.25")]}
    result = run(tmp_path, ["--stdin", "--json"], json.dumps(data).encode())
    assert result.returncode == 0 and json.loads(result.stdout) == compare(data)
    high = dict(FILL, price_usd="0.90", multiplier="100")
    invalid_return = run(tmp_path, ["--stdin"], json.dumps({"fills": [high]}).encode())
    assert b"Costs exceed the full payout" in invalid_return.stdout
    assert not list(tmp_path.iterdir())


def test_never_echo_bad_options_or_input(tmp_path, monkeypatch, capsys):
    good = json.dumps(FILL)
    dup = '{"fills":[],"fills":[' + good + "]}"
    for raw in (dup.encode(), b'{"fills":"private-marker"}', b"\xff", b"[]", b" " * 1048577):
        result = run(tmp_path, ["--stdin", "--json"], raw)
        assert result.returncode == 2 and json.loads(result.stdout)["status"] == "withheld"
        assert not result.stderr and b"private-marker" not in result.stdout
    monkeypatch.setattr(sys, "stdin", None)
    for args in ([], ["--stdin"], ["--demo", "--stdin"], ["--private-marker"], ["--dem"]):
        assert main(args) == 2
        output = capsys.readouterr()
        assert not output.err and "private-marker" not in output.out
    assert not list(tmp_path.iterdir())
