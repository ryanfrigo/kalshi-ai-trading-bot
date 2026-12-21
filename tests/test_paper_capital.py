"""Separate realized losses from the cost of every unresolved entry."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
import subprocess
import sys

import pytest

from kalshi_toolbox.paper.holdout import check_holdout
from kalshi_toolbox.paper.strategy import Strategy
from kalshi_toolbox.paper.study import Limits, Request, RequestLog, evaluate
from kalshi_toolbox.workbench import Rule
from tests.test_paper_cli import ROOT, invoke
from tests.test_paper_study import BUY, T, forecast, paid, snap


def two_entries(event="B"):
    # A settles exactly one minute before the next quote.
    second = replace(snap("B", 2, event), at=T + timedelta(seconds=3710), close=T + timedelta(hours=2))
    books = [snap("PRIOR", 0, "OLD"), snap("A", 1, "A"), second]
    outcomes = [paid("A"), paid("B", False, 7210)]
    return books, [], outcomes


def test_peak_open_cost_tracks_overlap_and_fees_across_events():
    books = [snap("A", 1), snap("B", 1), snap("C", 2, "ELSE")]
    s = evaluate(books, [], [paid(k) for k in "ABC"], rule=BUY).summary
    assert s["net_cents"] == 873 and s["realized_drawdown_cents"] == 0
    assert s["peak_open_cost_cents"] == 627
    assert s["peak_event_cost_cents"] == 418
    assert s["zero_payout_drawdown_cents"] == 627
    assert s["open_at_cost_cents"] == 0


def test_a_loss_plus_pending_debits_can_exceed_each_separate_high():
    books, _, outcomes = two_entries()
    s = evaluate(books[1:], [], [replace(outcomes[0], yes=False)], rule=BUY).summary
    assert s["net_cents"] is None and s["realized_drawdown_cents"] == 209
    assert s["peak_open_cost_cents"] == s["peak_event_cost_cents"] == 209
    assert s["zero_payout_drawdown_cents"] == 418


def test_subcent_request_costs_count_once_and_late_charges_are_not_forgotten():
    attempts = RequestLog((
        Request("first", "SIM-1", T, 6200, forecast()),
        Request("unused", "SIM-1", T + timedelta(seconds=1), 6200, None),
    ))
    s = evaluate([snap()], attempts, [paid()], rule=Rule("forecast", cost=5)).summary
    assert s["forecast_cost_microusd"] == 12400 and s["realized_drawdown_cents"] == 2
    assert s["peak_open_cost_cents"] == 209 and s["zero_payout_drawdown_cents"] == 211


@pytest.mark.parametrize("delay, fills", [(1, 2), (2, 1)])
@pytest.mark.parametrize("cash, event, same, reason", [(300, 500, False, "cash"), (600, 300, True, "event_cap")])
def test_settlement_at_a_quote_releases_cash_and_event_capacity(delay, fills, cash, event, same, reason):
    inputs = two_entries("A" if same else "B")
    baseline = check_holdout(*inputs, rule=BUY, cutoff=inputs[0][1].at,
                             limits=Limits(cash, 300, event), explain=True)
    result = check_holdout(*inputs, rule=BUY, cutoff=inputs[0][1].at,
                           limits=Limits(cash, 300, event), explain=True, settlement_delay_minutes=delay)
    late = result.pop("delayed")
    assert result == baseline
    assert late["minutes"] == delay
    assert late["summary"]["trades"] == fills
    assert late["summary"]["reasons"].get(reason, 0) == 2 - fills
    assert late["change_from_holdout"]["A"]["removed_contracts"] == (2 - fills) * 5
    assert late["change_from_holdout"]["A"]["net_cents"] == (2 - fills) * 209
    assert late["summary"]["net_cents"] == (82 if fills == 2 else 291)


def test_unconstrained_delay_changes_risk_without_changing_the_answer_or_calling_the_rule_twice():
    seen = []

    def decide(market):
        seen.append(market["ticker"])
        return {"side": "yes", "count": 5, "price": 0.4, "est_prob": 0.55}

    result = check_holdout(*two_entries(), rule=Strategy(decide), other=BUY, percent=50,
                           settlement_delay_minutes=1440)
    assert seen == ["PRIOR", "A", "B"]
    assert result["delayed"]["net_difference_cents"] == 0
    for key in ("summary", "comparison"):
        normal, late = result["holdout"][key], result["delayed"][key]
        assert normal["net_cents"] == late["net_cents"] == 82
        assert normal["zero_payout_drawdown_cents"] == normal["peak_open_cost_cents"] == 209
        assert late["zero_payout_drawdown_cents"] == late["peak_open_cost_cents"] == 418


def test_no_missing_payout_is_imputed_and_no_prices_are_rewritten():
    books, _, outcomes = two_entries()
    report = check_holdout(books, [], outcomes[:1], rule=BUY, other=BUY, percent=50,
                           settlement_delay_minutes=5, explain=True)
    late = report["delayed"]
    assert late["summary"]["net_cents"] is late["net_difference_cents"] is None
    assert late["change_from_holdout"] == {"A": None, "B": None}
    assert late["summary"]["peak_event_cost_cents"] == 209
    assert "PRIOR" not in json.dumps(report)


@pytest.mark.parametrize("delay", [True, 0, -1, 1.5, "30", 10**30])
def test_delay_requires_positive_representable_minutes_before_running_user_code(delay):
    def decide(market):
        pytest.fail("Callback ran before validation")

    with pytest.raises(ValueError):
        check_holdout(*two_entries(), rule=Strategy(decide), percent=50, settlement_delay_minutes=delay)


def test_delay_cannot_repair_a_future_leak():
    books, forecasts, outcomes = two_entries()
    outcomes[0] = replace(outcomes[0], at=books[1].at)
    with pytest.raises(ValueError, match="at or after settlement"):
        check_holdout(books, forecasts, outcomes, rule=BUY, percent=50, settlement_delay_minutes=300)


def test_overflow_is_private():
    books, _, outcomes = two_entries()
    outcomes[1] = replace(outcomes[1], at=datetime.max.replace(tzinfo=timezone.utc))
    with pytest.raises(ValueError, match="calendar"):
        check_holdout(books, [], outcomes, rule=BUY, percent=50, settlement_delay_minutes=1)


def test_cli_prints_exposure_and_separates_time_from_price_stress():
    args = ("--demo", "--holdout-pct", "25", "--settlement-delay-minutes", 1440,
            "--cash-cents", "1000", "--compare", "examples/forecast.json", "--explain")
    text = invoke(*args)
    assert "Holdout · settlement +1440 min" in text and "Peak committed" in text
    assert "zero-payout drawdown" in text and "blocked by cash" in text
    data = invoke(*args, "--json")
    assert data["delayed"]["minutes"] == 1440 and len(data["stress"]) == 2
    assert "SIM-" not in text + json.dumps(data)
    assert "delayed" not in invoke("--demo", "--holdout-pct", "25", "--json")


@pytest.mark.parametrize("mode", [(), ("--walk-forward", "3", "--compare", "examples/forecast.json")])
def test_cli_requires_a_holdout_for_a_delay(mode):
    assert "Use --settlement-delay-minutes with --holdout" in invoke(
        "--demo", *mode, "--settlement-delay-minutes", 1, success=False)


def test_itemized_attempts_stay_at_request_time_and_do_not_move_with_payouts():
    books, _, outcomes = two_entries()
    timed = RequestLog((
        Request("a", "A", books[1].at, 1, forecast("A", 1)),
        Request("b", "B", books[2].at, 0, forecast("B", 3710)),
        Request("no_answer", "A", books[2].at, 10_000, None),
    ))
    rule = Rule("forecast", cost=5)
    result = check_holdout(books, timed, outcomes, other_forecasts=RequestLog(()), rule=rule,
                           other=rule, percent=50, settlement_delay_minutes=2, limits=Limits(cash=300))
    for name in ("holdout", "delayed"):
        s = result[name]["summary"]
        assert (s["requests"], s["unanswered_requests"], s["forecast_cost_microusd"]) == (3, 1, 10_001)
        assert result[name]["comparison"]["forecast_cost_microusd"] == 0
    assert result["holdout"]["summary"]["trades"] == 2
    assert result["delayed"]["summary"]["reasons"] == {"filled": 1, "cash": 1}
    assert result["delayed"]["summary"]["zero_payout_drawdown_cents"] == 211


def test_outstanding_fill_cannot_pay_a_bill_with_future_proceeds():
    books, _, outcomes = two_entries()
    attempts = RequestLog((
        Request("a", "A", books[1].at, 0, forecast("A", 1)),
        Request("b", "B", books[2].at, 10_000, None),
    ))
    inputs = dict(rule=Rule("forecast"), limits=Limits(cash=209), percent=50)
    result = check_holdout(books, attempts, outcomes, **inputs)
    assert result["holdout"]["summary"]["net_cents"] == 290
    with pytest.raises(ValueError, match="exceed available paper cash"):
        check_holdout(books, attempts, outcomes, settlement_delay_minutes=2, **inputs)


def test_cli_delay_is_aggregate_only_and_rejects_invalid_minutes():
    args = ("--demo", "--holdout-pct", 25, "--json", "--settlement-delay-minutes")
    assert "aggregate" in invoke(*args, 1, "--decisions", success=False)
    assert "positive whole minutes" in invoke(*args, 0, success=False)


def test_complete_settlement_walkthrough_without_dependencies():
    example = subprocess.run(
        [sys.executable, "-SB", "-m", "examples.10_settlement_delay"], cwd=ROOT,
        env={"PATH": os.defpath}, capture_output=True, text=True, check=True, timeout=10,
    )
    assert not example.stderr
    lines = [line.split() for line in example.stdout.splitlines() if "+24h" in line]
    assert len(lines) == 6
    assert lines[0] == ["1", "+24h", "47", "-16", "953", "504", "953", "516", "no"]
    assert [row[0] for row in lines if row[-1] == "yes"] == ["3", "6"]
    assert "2 of 6 pass both timelines. Target 4 of 6." in example.stdout
    assert "unchanged fills and net" in example.stdout
