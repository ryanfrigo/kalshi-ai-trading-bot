"""Synthetic single-market inventory arithmetic. No exchange or account reads."""

import json
import os
import subprocess
import sys
from decimal import Decimal, Inexact, localcontext
from pathlib import Path

import pytest

from kalshi_toolbox.order_effect import demo, explain_fill


def review(**kwargs):
    data = dict(position="6", side="no", action="buy", requested="9", filled="8", price_cents=37)
    return explain_fill(**dict(data, **kwargs))


@pytest.mark.parametrize(
    "filled,after,closed,opened,effect",
    [
        ("0", "6.00", "0.00", "0.00", "unfilled"),
        ("0.01", "5.99", "0.01", "0.00", "reduced"),
        ("5.99", "0.01", "5.99", "0.00", "reduced"),
        ("6", "0.00", "6.00", "0.00", "closed"),
        ("6.01", "-0.01", "6.00", "0.01", "flipped"),
        ("9", "-3.00", "6.00", "3.00", "flipped"),
    ],
)
def test_one_fill_can_both_reduce_and_open(filled, after, closed, opened, effect):
    result = review(filled=filled)
    assert result["position_before"] == "6.00"
    assert result["position_after"] == after
    assert result["closed"] == closed and result["opened"] == opened
    assert result["effect"] == effect and result["opposes_position"] is True
    assert result["max_close"] == "6.00"
    assert result["book_side"] == "ask" and result["yes_price_cents"] == 63
    assert result["equivalent"] == {"side": "yes", "action": "sell", "price_cents": 63}


@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize("side", ["yes", "no"])
def test_equivalent_wording_matches_the_v2_book(action, side):
    from kalshi_toolbox.clients.kalshi_client import build_order_v2_payload

    for cents in range(1, 100):
        a = review(action=action, side=side, price_cents=cents)
        b = review(**a["equivalent"])
        wire = build_order_v2_payload(
            "SAMPLE", "example", side, action, 9, **{side + "_price": cents}
        )
        assert a["book_side"] == b["book_side"] == wire["side"]
        assert a["yes_price_cents"] == b["yes_price_cents"] == Decimal(wire["price"]) * 100
        for key in (
            "position_after",
            "closed",
            "opened",
            "max_close",
            "effect",
            "opposes_position",
        ):
            assert a[key] == b[key]


@pytest.mark.parametrize("side", ["yes", "no"])
@pytest.mark.parametrize("action", ["buy", "sell"])
def test_inventory_identity_on_both_sides(side, action):
    direction = (1 if side == "yes" else -1) * (1 if action == "buy" else -1)
    for starting in range(-10, 11):
        for filled in range(10):
            result = review(position=str(starting), side=side, action=action, filled=str(filled))
            after = starting + direction * filled
            assert Decimal(result["position_after"]) == after
            assert Decimal(result["closed"]) + Decimal(result["opened"]) == filled
            assert abs(starting) - Decimal(result["closed"]) + Decimal(result["opened"]) == abs(
                after
            )
            assert result["opposes_position"] is (starting * direction < 0)
            assert Decimal(result["max_close"]) == min(9, max(0, -starting * direction))
            if filled and starting * direction >= 0:
                assert result["effect"] == ("added" if starting else "opened")


def test_large_decimal_quantities_are_exact_under_a_hostile_context():
    with localcontext() as ctx:
        ctx.prec = 1
        ctx.traps[Inexact] = True
        result = review(position="99999999999999999.99", filled="0.01")
        assert result["position_after"] == "99999999999999999.98"
        assert review(position="-0.00", filled="0.00")["position_after"] == "0.00"


@pytest.mark.parametrize(
    "bad",
    [
        {"position": " 4"},
        {"position": "+2"},
        {"position": "4e2"},
        {"position": "-.1"},
        {"position": 0},
        {"position": True},
        {"position": "1.000"},
        {"position": "1" * 18},
        {"requested": "0"},
        {"requested": "-1"},
        {"requested": "1.0"},
        {"requested": False},
        {"filled": "9.01"},
        {"filled": "-0.00"},
        {"filled": "0.001"},
        {"filled": "nan"},
        {"filled": False},
        {"filled": 1.0},
        {"price_cents": True},
        {"price_cents": 0},
        {"price_cents": 100},
        {"price_cents": 37.0},
        {"action": "BUY"},
        {"side": "bid"},
    ],
)
def test_bad_inputs_never_return_a_projection(bad):
    with pytest.raises(ValueError):
        review(**bad)


@pytest.mark.parametrize(
    "case,effect", [("flip", "flipped"), ("trim", "reduced"), ("add", "added"), ("open", "opened")]
)
def test_fixed_cases_are_replayable(case, effect):
    result = demo(case)
    assert result["case"] == case and result["source"] == "fictional"
    assert result["effect"] == effect
    assert demo(case, filled="0")["effect"] == "unfilled"
    assert demo(case, as_sell=True)["position_after"] == result["position_after"]
    assert demo(case)["effect"] == effect


def test_text_labels_one_hypothetical_fill_in_two_ways(tmp_path):
    out = run(tmp_path, "--filled", "6.01")
    assert "Buy NO at 37 cents = Sell YES at 63 cents" in out.stdout
    assert "0.01 NO" in out.stdout and "6.00 closed" in out.stdout
    assert "0.01 opened" in out.stdout and not out.stderr


def run(root, *args):
    command = [
        sys.executable,
        "-I",
        "-S",
        "-B",
        "-c",
        "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); "
        "runpy.run_module('kalshi_toolbox.order_effect', run_name='__main__')",
        str(Path(__file__).resolve().parents[1]),
        *args,
    ]
    return subprocess.run(
        command,
        cwd=root,
        env={"HOME": str(root), "PATH": os.defpath},
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_offline_command_has_no_runtime_or_sdk_requirement(tmp_path):
    text = run(tmp_path)
    assert text.returncode == 0 and "Fictional" in text.stdout and "2.00 NO" in text.stdout
    data = run(tmp_path, "--case", "flip", "--filled", "6", "--as-sell", "--json")
    assert data.returncode == 0 and not data.stderr
    assert json.loads(data.stdout) == demo("flip", filled="6", as_sell=True)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "args",
    [
        ["--filled", "wrong-private"],
        ["--filled", "10"],
        ["--case", "wrong-private"],
        ["--path", "wrong-private"],
    ],
)
def test_bad_command_has_no_projection_or_input_echo(tmp_path, args):
    result = run(tmp_path, *args)
    assert result.returncode == 2 and not result.stdout
    assert "wrong-private" not in result.stderr and "Traceback" not in result.stderr
    assert not list(tmp_path.iterdir())
