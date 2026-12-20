"""A change in net P&L must reconcile to contracts, entry prices and costs."""

import json
from pathlib import Path

import pytest

from kalshi_toolbox.paper.attribution import explain_gap
from kalshi_toolbox.paper.forecasts import Request, RequestLog
from kalshi_toolbox.paper.study import evaluate, synthetic
from kalshi_toolbox.workbench import Rule
from tests.test_paper_cli import invoke
from tests.test_paper_study import T, forecast, paid, snap

FIXTURE = Path("examples/forecast_pair")
PAIR = (
    "--books", FIXTURE / "two_quotes.jsonl", "--outcomes", FIXTURE / "outcomes.jsonl",
    "--rule", "examples/forecast.json", "--requests", FIXTURE / "early.jsonl",
    "--compare-requests", FIXTURE / "late.jsonl",
)


def test_separate_price_quantity_and_fee_change_in_the_timing_exercise():
    report = invoke(*PAIR, "--explain", "--json")
    gap = report["gap_breakdown"]
    assert gap["common_contracts"] == gap["retimed_contracts"] == 4
    assert gap["price_cents"] == 76
    assert gap["added_contracts"] == 16 and gap["added_gross_cents"] == 560
    assert gap["removed_contracts"] == gap["removed_gross_cents"] == 0
    assert gap["fee_effect_cents"] == -28 and gap["forecast_effect_cents"] == 0
    assert gap["net_cents"] == 608 and gap["net_microusd"] == 6080000
    assert "SIM-" not in json.dumps(report)
    text = invoke(*PAIR, "--explain")
    assert "4 shared" in text and "76¢" in text and "16 added" in text and "560¢" in text
    assert "SIM-" not in text and "DEMO-" not in text
    assert "gap_breakdown" not in invoke(*PAIR, "--json")


def test_worse_prices_can_reduce_losses_by_preventing_entries():
    args = ("--demo", "--sample", 5, "--rule", "examples/forecast.json", "--holdout-pct", 25)
    report = invoke(*args, "--explain", "--json")
    assert report["holdout"]["summary"]["net_cents"] == 186
    first, second = report["stress"]
    assert first["change_from_holdout"]["A"]["net_cents"] == -19
    assert second["summary"]["net_cents"] == 346
    gap = second["change_from_holdout"]["A"]
    assert gap["common_contracts"] == 15 and gap["price_cents"] == -30
    assert gap["removed_contracts"] == 4 and gap["removed_gross_cents"] == 184
    assert gap["added_contracts"] == gap["added_gross_cents"] == 0
    assert gap["fee_effect_cents"] == 6 and gap["net_cents"] == 160
    assert "B" not in second["change_from_holdout"]
    assert "change_from_holdout" not in invoke(*args, "--json")["stress"][0]
    text = invoke(*args, "--explain")
    assert "A vs holdout" in text and "4 removed" in text and "184¢" in text


def test_different_sides_are_never_matched():
    inputs = [snap()], [], [paid()]
    a = evaluate(*inputs, rule=Rule("yes", size=2))
    b = evaluate(*inputs, rule=Rule("no", limit=80, size=2))
    gap = explain_gap(a, b, inputs[2])
    assert gap["switched_markets"] == 1 and gap["common_contracts"] == 0
    assert gap["price_cents"] == 0 and gap["added_contracts"] == gap["removed_contracts"] == 2
    assert gap["added_gross_cents"] == 120 and gap["removed_gross_cents"] == 124


def test_subcent_forecast_costs_reconcile_separately_after_rounding():
    def run(charge):
        log = RequestLog((Request("A", "SIM-1", T, charge, forecast()),))
        return evaluate([snap()], log, [paid()], rule=Rule("forecast"))
    gap = explain_gap(run(10001), run(9999), [paid()])
    assert gap["forecast_effect_cents"] == gap["net_cents"] == -1
    assert gap["forecast_effect_microusd"] == gap["net_microusd"] == -2


def test_withhold_open_results_even_if_the_other_side_passes():
    open_ = evaluate([snap()], rule=Rule("yes"))
    idle = evaluate([snap()], rule=Rule("yes", limit=1))
    assert explain_gap(open_, idle, []) is None
    assert explain_gap(idle, open_, []) is None


@pytest.mark.parametrize("sample", range(1, 7))
def test_arithmetic_reconciles_in_both_directions_including_sides_and_stress(sample):
    inputs = synthetic(sample)
    rules = [Rule("forecast", cost=1), Rule("yes"), Rule("no", size=1, move=3), Rule("yes", limit=1)]
    runs = [evaluate(*inputs, rule=r) for r in rules]
    for a in runs:
        for b in runs:
            gap = explain_gap(a, b, inputs[2])
            reverse = explain_gap(b, a, inputs[2])
            assert gap["common_contracts"] + gap["added_contracts"] == a.summary["contracts"]
            assert gap["common_contracts"] + gap["removed_contracts"] == b.summary["contracts"]
            assert gap["net_cents"] == a.summary["net_cents"] - b.summary["net_cents"]
            assert gap["net_cents"] == sum(gap[k] for k in (
                "price_cents", "added_gross_cents", "removed_gross_cents",
                "fee_effect_cents", "forecast_effect_cents",
            ))
            assert gap["added_gross_cents"] == -reverse["removed_gross_cents"]
            assert gap["price_cents"] == -reverse["price_cents"]


def test_require_comparable_inputs_and_matching_settlements():
    a = evaluate([snap()], [], [paid()], rule=Rule("yes"))
    b = evaluate([snap(second=1)], [], [paid()], rule=Rule("yes"))
    with pytest.raises(ValueError):
        explain_gap(a, b, [paid()])
    for bad in ([], [paid(yes=False)], [paid(), paid()]):
        with pytest.raises(ValueError):
            explain_gap(a, a, bad)
    assert "--explain" in invoke("--demo", "--explain", success=False)


def test_paired_holdout_has_separate_explanations_for_both_rules():
    result = invoke("--demo", "--compare", "examples/forecast.json", "--holdout-pct", 25,
                    "--explain", "--json")
    for case in [result["earlier"], result["holdout"], *result["stress"]]:
        assert case["gap_breakdown"]["net_cents"] == case["net_difference_cents"]
    for case in result["stress"]:
        for label, key in (("A", "summary"), ("B", "comparison")):
            assert case["change_from_holdout"][label]["net_cents"] == (
                case[key]["net_cents"] - result["holdout"][key]["net_cents"]
            )
    assert "SIM-" not in json.dumps(result)
