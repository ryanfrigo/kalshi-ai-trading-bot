"""One trusted decide(market) callback can use both replay tools."""

from dataclasses import replace
from datetime import timedelta
import importlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from kalshi_toolbox.paper.forecasts import Request, RequestLog
from kalshi_toolbox.paper.holdout import check_holdout
from kalshi_toolbox.paper.strategy import Strategy
from kalshi_toolbox.paper.study import Limits, evaluate, synthetic
from kalshi_toolbox.workbench import Rule
from tests.test_paper_study import BOOK, T, forecast, paid, snap


def yes(market):
    return {"side": "yes", "count": 5, "price": 0.60, "est_prob": market["yes_ask"]}


@pytest.mark.parametrize("sample", range(1, 7))
@pytest.mark.parametrize("move", [0, 1, 2])
def test_same_fixed_entry_and_controls_as_the_builder(sample, move):
    inputs = synthetic(sample)
    reference = evaluate(*inputs, rule=Rule("yes", move=move))
    custom = evaluate(*inputs, rule=Strategy(yes, move=move))
    assert {k: custom.summary[k] for k in reference.summary} == reference.summary
    for row, expected in zip(custom.rows, reference.rows, strict=True):
        assert {k: row[k] for k in expected} == expected
    assert custom.summary["strategy_calls"] == 48 and custom.summary["proposals"] == 48


def test_no_future_fields_or_model_data_by_default_and_no_references_to_input_book():
    books = [snap(), snap(second=2)]
    seen = []

    def inspect(market):
        seen.append(market.copy())
        market["yes_ask"] = 0.01
        return {**yes(market), "rationale": "never-export", "result": "never-export"}

    report = evaluate(books, [forecast()], [paid()], rule=Strategy(inspect))
    assert seen[0] == {
        "ticker": "SIM-1", "event_ticker": "SIM", "ts": T.isoformat(),
        "close": books[0].close.isoformat(), "yes_ask": 0.40, "no_ask": 0.62,
        "yes_bid": 0.38, "no_bid": 0.60, "yes_depth": 5, "no_depth": 9,
    }
    assert len(seen) == 2 and seen[1]["ts"] == books[1].at.isoformat()
    assert "never-export" not in json.dumps((report.rows, report.summary))
    assert report.rows[0]["price_cents"] == 40
    assert report.rows[1]["reason"] == "already_held"
    assert books[0].book == BOOK and report.summary["trades"] == 1


def test_snapshot_availability_and_expense_are_independent():
    books = [snap(), snap(second=2), snap(second=4)]
    log = RequestLog((
        Request("x", "SIM-1", T, 2050, forecast(second=1, yes_pct=61)),
        Request("y", "SIM-1", T + timedelta(seconds=3), 1, None),
    ))
    seen = []
    rule = Strategy(lambda row: seen.append(row), forecasts=True, cost=3)
    report = evaluate(books, log, [paid()], rule=rule, limits=Limits(forecast_age=2))
    assert [row["reason"] for row in report.rows] == ["missing", "pass", "stale"]
    assert len(seen) == 1 and seen[0]["model_prob"] == 0.61
    assert seen[0]["ts"] == books[1].at.isoformat()
    assert report.summary["net_microusd"] == -2051
    assert report.summary["net_cents"] == -1 and report.summary["unanswered_requests"] == 1
    assert report.summary["scored_markets"] == 1


def test_billing_still_applies_to_missing_and_passed_entries():
    result = evaluate([snap(), snap(second=2)], [forecast(second=1)], [paid()],
                      rule=Strategy(lambda row: None, forecasts=True, cost=3))
    assert result.summary["net_cents"] == -6 and result.summary["proposals"] == 0
    assert result.summary["strategy_calls"] == 1
    assert result.summary["reasons"] == {"missing": 1, "pass": 1}


def test_proposal_cannot_override_entry_limits_or_execution_evidence():
    proposal = {"side":"no", "price":0.99, "est_prob":0.75, "count":25,
                "fee":0, "filled":25, "dry":False, "result":"yes"}
    rule = Strategy(lambda _: proposal, limit=63, size=12)
    row, = evaluate([snap()], rule=rule).rows
    assert row["price_cents"] == 62 and row["filled"] == 9
    assert row["reason"] == "partial" and row["fee_cents"] == 15
    assert row["limit_cents"] == 63 and row["requested"] == 12
    assert row["est_prob"] == 0.75
    assert evaluate([snap()], rule=replace(rule, move=2)).rows[0]["reason"] == "limit"
    assert evaluate([snap()], rule=rule, limits=Limits(per_order=500)).rows[0]["reason"] == "order_cap"
    assert evaluate([snap()], rule=rule, limits=Limits(cash=500)).rows[0]["reason"] == "cash"
    assert evaluate([snap()], rule=rule, limits=Limits(per_event=500)).rows[0]["reason"] == "event_cap"


def test_omitted_limit_stays_at_first_ask_even_during_stress():
    rule = Strategy(lambda row: {"side":"yes", "est_prob":0.51})
    assert evaluate([snap()], rule=rule).rows[0]["limit_cents"] == 40
    assert evaluate([snap()], rule=replace(rule, move=1)).rows[0]["reason"] == "limit"


def test_stress_uses_frozen_proposals_even_when_fill_eligibility_changes():
    calls = []
    def changing(m):
        calls.append(m["ticker"])
        return yes(m)
    report = check_holdout(*synthetic(2), rule=Strategy(changing), other=Rule("yes"), percent=25)
    assert calls == [f"SIM-{i:02d}" for i in range(1, 49)]
    for row in [report["earlier"], report["holdout"], *report["stress"]]:
        assert row["net_difference_cents"] == 0
        assert row["difference_without_best_event_cents"] == 0
    assert "SIM-" not in json.dumps(report)


def test_never_call_the_rule_on_bad_data_or_an_unavailable_book():
    called = []
    rule = Strategy(lambda m: called.append(1))
    with pytest.raises(ValueError):
        evaluate([snap(second=1), snap(second=0)], rule=rule)
    assert evaluate([snap(book=None)], rule=rule).rows[0]["reason"] == "unavailable"
    assert not called


@pytest.mark.parametrize("patch", [
    {"side": "sell"}, {"count": True}, {"count": 0}, {"count": 1.5}, {"price": 0.451},
    {"price": "0.45"}, {"price": float("nan")}, {"est_prob": True}, {"est_prob": 1.1},
])
def test_refuse_invalid_callback_result(patch):
    with pytest.raises(ValueError):
        evaluate([snap()], rule=Strategy(lambda m: {**yes(m), **patch}))


@pytest.mark.parametrize("settings", [
    {"size": 0}, {"size": 21}, {"limit": 0}, {"limit": 100}, {"move": -1}, {"move": True},
    {"forecasts": "false"}, {"cost": 1}, {"cost": 101, "forecasts": True},
])
def test_refuse_invalid_policy(settings):
    with pytest.raises(ValueError):
        Strategy(yes, **settings)


def test_public_example_reproduces_both_rules_and_fails_its_target():
    example = importlib.import_module("examples.08_compare_strategies")
    passes = []
    for n in range(1, 7):
        report = example.compare(n)
        control = check_holdout(
            *synthetic(n), percent=25, rule=Rule("forecast", cost=1), other=Rule("yes")
        )
        for a, b in zip(
            [report["earlier"], report["holdout"], *report["stress"]],
            [control["earlier"], control["holdout"], *control["stress"]], strict=True,
        ):
            assert a["net_difference_cents"] == b["net_difference_cents"]
            assert a["difference_without_best_event_cents"] == b["difference_without_best_event_cents"]
            for key in ("summary", "comparison"):
                for field in ("net_cents", "contracts", "fees_cents", "realized_drawdown_cents"):
                    assert a[key][field] == b[key][field]
        held = report["holdout"]
        if min(held["summary"]["net_cents"], held["difference_without_best_event_cents"],
               report["stress"][1]["summary"]["net_cents"]) > 0:
            passes.append(n)
    assert passes == [3, 6]


def test_example_runs_without_third_party_packages_or_credentials():
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run(
        [sys.executable, "-SB", "-m", "examples.08_compare_strategies"],
        cwd=root, capture_output=True, text=True, check=True, timeout=15,
    )
    assert "2 of 6 pass" in run.stdout and "SIM-" not in run.stdout
    assert not run.stderr


def test_itemized_log_and_held_out_forecasts_have_identical_costs_to_fixed_rule():
    example = importlib.import_module("examples.08_compare_strategies")
    books, forecasts, outcomes = synthetic(3)
    log = RequestLog(tuple(
        Request("r" + str(i), p.ticker, p.at, 10000, p) for i, p in enumerate(forecasts)
    ))
    result = check_holdout(
        books, log, reversed(outcomes), percent=25,
        rule=Strategy(example.decide, forecasts=True, cost=80),
        other=Rule("forecast", cost=1), other_forecasts=forecasts,
    )
    for part, size in (("earlier", 36), ("holdout", 12)):
        assert result[part]["summary"]["forecast_cost_cents"] == size
        assert result[part]["paired_forecasts"]["scored_markets"] == size
        assert result[part]["net_difference_microusd"] == 0


def test_daily_replay_loader_recognizes_the_same_decision_function():
    from kalshi_toolbox.sim.commands import load_decide

    root = Path(__file__).resolve().parents[1]
    callback = load_decide(str(root / "examples/08_compare_strategies.py"))
    assert callback({"yes_ask": 0.40, "no_ask": 0.61}) is None
    signal = callback({"yes_ask": 0.40, "no_ask": 0.61, "model_prob": 0.70})
    assert signal == {"side": "yes", "count": 5, "price": 0.60, "est_prob": 0.70}
