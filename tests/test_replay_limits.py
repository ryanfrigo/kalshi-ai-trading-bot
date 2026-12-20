"""Invalid limit units must not silently select a subset of simulated orders."""

import json
from decimal import Decimal, localcontext
from importlib import import_module
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.sim import commands, replay
from kalshi_toolbox.sim.practice import run_practice
from tests.test_sim import T0, row, write_day


@pytest.mark.parametrize(
    "price",
    [
        45, 0, 1.0, -0.5, True, False, "0.45", "HIDDEN", [], {}, float("nan"),
        float("inf"), Decimal("sNaN"), Decimal("0.45000000000000001"), 0.401, 0.1 + 0.2,
        pytest.param(10**5000, id="oversized"),
    ],
)
async def test_bad_limit_is_an_input_error_before_the_guarded_call(price, monkeypatch):
    submit = AsyncMock(return_value={"ok": False})
    monkeypatch.setattr(import_module("kalshi_toolbox.sim.replay"), "place_guarded_order", submit)
    with pytest.raises(ValueError, match=r"decide\(\).*price.*dollars") as error:
        await replay(
            [(T0, [row("HIDDEN")])],
            lambda _: {"side": "yes", "est_prob": 0.5, "price": price},
        )
    submit.assert_not_called()
    assert "HIDDEN" not in str(error.value)


@pytest.mark.parametrize("price,filled", [(None, True), (0.01, False), (Decimal("0.400"), True), (0.99, True)])
async def test_valid_limit_still_uses_the_ask_and_respects_nonfills(price, filled):
    result = await replay(
        [(T0, [row()])], lambda _: {"side": "yes", "est_prob": 0.5, "price": price}
    )
    if filled:
        assert [e["price"] for e in result.entries] == [0.40]
    else:
        assert not result.entries and result.refused == {"no_fill": 1}


def test_mixed_units_withhold_both_practice_runs_and_keep_previous_report(tmp_path, monkeypatch):
    script = tmp_path / "HIDDEN.py"
    script.write_text(
        "prices = iter([0.45, 45])\n"
        "def decide(market):\n"
        "    return {'side':'no', 'est_prob':0.5, 'price':next(prices, 0.45)}\n"
    )
    compare = AsyncMock(side_effect=AssertionError("unexpected simulation"))
    monkeypatch.setattr("kalshi_toolbox.sim.practice._compare", compare)
    report = tmp_path / "saved.html"
    report.write_text("earlier")
    output = []
    for as_json in (True, False):
        assert run_practice(
            strategy=str(script), as_json=as_json, html=str(report), out=output.append
        ) == 1
    compare.assert_not_called()
    assert json.loads(output[0]) == {"source": "synthetic", "error": "price"}
    assert "price" in output[1] and "dollars" in output[1] and "0.45" in output[1]
    assert "HIDDEN" not in "".join(output) and report.read_text() == "earlier"


@pytest.mark.parametrize("as_json", [True, False])
def test_limit_is_checked_before_order_caps_or_outcome_fetch(tmp_path, monkeypatch, as_json):
    write_day(tmp_path, 0, [row("M-1"), row("M-2")])
    limits = iter([0.45, Decimal("0.451")])

    def decide(_):
        return {"side": "yes", "est_prob": 0.5, "price": next(limits)}

    fetch = AsyncMock(return_value={})
    monkeypatch.setattr(commands, "load_decide", lambda _: decide)
    monkeypatch.setattr(commands, "_fetch", fetch)
    output = []
    report = tmp_path / "report.html"
    with localcontext() as context:
        context.prec = 2
        status = commands.run_backtest(
            "HIDDEN", str(tmp_path), max_orders_per_day=1, as_json=as_json,
            html=str(report), out=output.append, log=lambda _: None,
        )
    fetch.assert_not_called()
    assert status == 1 and len(output) == 1 and not report.exists()
    if as_json:
        assert json.loads(output[0]) == {"error": "price"}
    else:
        assert "dollars" in output[0] and "0.45" in output[0]
    assert "HIDDEN" not in output[0]


@pytest.mark.parametrize("bad", [{"side": "HIDDEN"}, {"count": 0}, {"est_prob": True}])
def test_the_same_rule_applies_to_other_required_fields(tmp_path, monkeypatch, bad):
    write_day(tmp_path, 0, [row("M-1"), row("M-2")])
    first = {"side": "yes", "est_prob": 0.5}
    both = iter([first, {**first, **bad}])
    monkeypatch.setattr(commands, "load_decide", lambda _: lambda market: next(both))
    output = []
    assert commands.run_backtest(
        "HIDDEN", str(tmp_path), max_orders_per_day=1, fetch=False,
        as_json=True, out=output.append, log=lambda _: None,
    ) == 1
    assert json.loads(output[0]) == {"error": "decision"}


def test_prefilter_freezes_values_once_per_snapshot(tmp_path):
    class ChangingEstimate:
        value = 0.4

        def __float__(self):
            return self.value

    estimate = ChangingEstimate()
    path = write_day(tmp_path, 0, [row("M-1"), row("M-2")])

    def decide(market):
        if market["ticker"] == "M-2":
            estimate.value = 0.6
        return {"side": "yes", "est_prob": estimate}

    [(_, rows)] = commands.prefilter([path], decide)
    assert [r["_replay_decision"]["est_prob"] for r in rows] == [0.4, 0.6]
