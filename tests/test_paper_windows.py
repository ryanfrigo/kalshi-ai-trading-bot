"""Out-of-sample choice uses only complete earlier windows and pays for research."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json

import pytest

from kalshi_toolbox.paper.books import Top
from kalshi_toolbox.paper.forecasts import Forecast, Request, RequestLog
from kalshi_toolbox.paper.strategy import Strategy
from kalshi_toolbox.paper.study import Limits, Outcome, Snapshot, evaluate, synthetic
from kalshi_toolbox.workbench import Rule
from tests.test_paper_cli import ROOT, invoke

START = datetime(2031, 1, 1, tzinfo=timezone.utc)
A, B = Rule("yes", limit=70, size=1), Rule("no", limit=70, size=1)
MODEL = Rule("forecast", cost=1, limit=70, size=1)


def sample(results=(False, True, False, True)):
    data = [], [], []
    for i, yes in enumerate(results):
        t = START + timedelta(days=i)
        name = f"PRIVATE-{i}"
        data[0].append(Snapshot(name, name, t, t + timedelta(hours=1), Top(4000, 6200, 100, 100)))
        data[1].append(Forecast(name, t, 80))
        data[2].append(Outcome(name, t + timedelta(hours=2), yes))
    return data


def study(data, *, a=A, b=B, windows=3, **kw):
    from kalshi_toolbox.paper.windows import walk_forward

    return walk_forward(*data, rule=a, other=b, windows=windows, **kw)


def choices(report):
    return [w["choice"] for w in report["windows"]]


def test_switches_can_lose_even_if_each_choice_won_earlier():
    r = study(sample())
    assert r["warmup"]["events"] == 1
    assert choices(r) == ["B", "A", "B"]
    assert [w["prior_gap_cents"] for w in r["windows"]] == [78, -44, 34]
    assert [w["eligible_windows"] for w in r["windows"]] == [1, 2, 3]
    assert [w["selected_cents"] for w in r["windows"]] == [-64, -42, -64]
    assert r["summary"]["baseline_cents"] == 74
    assert r["summary"]["selected_cents"] == -170
    assert r["summary"]["gap_cents"] == -244
    assert r["summary"]["gap_without_best_event_cents"] == -244
    assert r["summary"]["positive_windows"] == 0
    assert [s["extra_cents"] for s in r["stress"]] == [1, 2]
    assert "PRIVATE-" not in json.dumps(r)


def test_last_outcome_cannot_change_any_selection_and_ties_keep_the_baseline():
    r = study(sample())
    assert choices(study(sample((False, True, False, False)))) == choices(r)
    assert choices(study(sample(), b=A)) == ["A"] * 3


def test_simultaneous_settlement_is_too_late_and_later_windows_can_use_the_result():
    books, answers, outcomes = sample()
    outcomes[0] = replace(outcomes[0], at=books[1].at)
    r = study((books, answers, list(reversed(outcomes))))
    assert choices(r) == ["A", "A", "B"]
    assert r["windows"][0]["prior_gap_cents"] is None
    assert r["windows"][1]["eligible_windows"] == 2


def test_every_market_including_an_abstention_needs_an_outcome():
    books, answers, outcomes = sample()
    books[0] = replace(books[0], book=None)
    r = study((books, answers, outcomes[1:]))
    assert r["status"] == "pending" and r["missing"] == 1
    assert r["summary"] is None and r["stress"] == []
    assert r["windows"][0]["eligible_windows"] == 0
    assert r["windows"][0]["choice"] == "A"
    assert r["windows"][1]["eligible_windows"] == 1


def test_debut_ties_and_later_books_of_the_same_event_cannot_switch_cohorts():
    books, _, outcomes = sample()
    twin = replace(books[0], ticker="SIBLING", event="OTHER")
    later = replace(books[1], ticker="LATER", event=books[0].event)
    books = [books[0], twin, books[1], later, *books[2:]]
    outcomes += [replace(outcomes[0], ticker=twin.ticker), replace(outcomes[1], ticker=later.ticker)]
    r = study((books, [], outcomes))
    assert (r["warmup"]["events"], r["warmup"]["markets"]) == (2, 3)
    assert [w["events"] for w in r["windows"]] == [1, 1, 1]
    assert [w["eligible_windows"] for w in r["windows"]] == [0, 2, 3]


def test_monitoring_costs_money_even_when_the_price_rule_is_selected():
    r = study(sample(), b=MODEL)
    assert choices(r) == ["A"] * 3
    assert r["summary"]["baseline_cents"] == 74
    assert r["summary"]["selected_cents"] == 71
    assert r["summary"]["monitoring_cents"] == 3
    assert r["summary"]["gap_cents"] == -3
    assert r["summary"]["gap_after_setup_cents"] == -4
    assert r["warmup"]["monitoring_cents"] == 1
    assert all(s["gap_after_setup_cents"] == -4 for s in r["stress"])


def test_itemized_costs_include_failures_and_round_once_per_window():
    books, forecasts, outcomes = sample()
    requests = RequestLog(tuple(
        Request(f"call-{i}-{n}", p.ticker, p.at, 4001, p if n == 0 else None)
        for i, p in enumerate(forecasts) for n in range(2)
    ))
    r = study((books, requests, outcomes), b=replace(MODEL, cost=88))
    assert r["warmup"]["monitoring_cents"] == 1
    assert r["summary"]["monitoring_cents"] == 3
    assert r["summary"]["monitoring_microusd"] == 3 * 8002
    assert r["summary"]["gap_after_setup_cents"] == -4
    assert choices(r) == ["A"] * 3
    with pytest.raises(ValueError, match="forecast"):
        study((books, requests, outcomes))


def test_monitoring_is_debited_before_a_price_only_fill():
    r = study(sample((True,) * 4), b=MODEL, limits=Limits(cash=42))
    assert choices(r) == ["A"] * 3
    assert r["summary"]["selected_cents"] == -3  # no room for the 42c entry
    assert r["summary"]["baseline_cents"] == 3 * 58


def test_callbacks_run_once_in_time_order_and_never_run_again_for_stress():
    seen = []

    def pick(m):
        seen.append(m["ts"])
        assert "result" not in m and "model_prob" not in m
        return {"side": "yes", "est_prob": 0.7, "count": 1, "price": 0.70}

    books, answers, payouts = sample()
    later = replace(books[2], ticker="C", event=books[0].event, at=books[2].at + timedelta(seconds=1))
    books.insert(3, later)
    payouts.append(replace(payouts[2], ticker="C"))
    result = study((books, answers, payouts), a=Strategy(pick))
    assert seen == [b.at.isoformat() for b in books]
    assert result["windows"][0]["eligible_windows"] == 0


@pytest.mark.parametrize("k", [0, 1, -1, 4, 3.0, True])
def test_requires_warmup_and_multiple_distinct_test_starts(k):
    with pytest.raises(ValueError):
        study(sample(), windows=k)


@pytest.mark.parametrize("sample_id", range(1, 7))
def test_independent_prices_and_outcomes_agree_with_each_window(sample_id):
    data = synthetic(sample_id)
    r = study(data, a=Rule("yes"), b=Rule("forecast", cost=1))
    assert r["status"] == "complete"
    prior = cumulative = 0
    for i, window in enumerate([r["warmup"], *r["windows"]]):
        segment = tuple(items[i * 12:(i + 1) * 12] for items in data)
        a = evaluate(*segment, rule=Rule("yes")).summary["net_cents"]
        b = evaluate(*segment, rule=Rule("forecast", cost=1)).summary["net_cents"]
        assert (window["a_cents"], window["b_cents"]) == (a, b)
        if i:
            assert window["choice"] == ("B" if prior > 0 else "A")
            cumulative += b if prior > 0 else a - 12
        prior += b - a
    assert r["summary"]["selected_cents"] == cumulative


def test_forecast_source_is_shared_and_never_billed_twice():
    r = study(sample(), a=MODEL, b=MODEL)
    assert r["summary"]["gap_cents"] == 0
    assert r["summary"]["monitoring_cents"] == 3
    assert r["summary"]["gap_after_setup_cents"] == -1
    with pytest.raises(ValueError, match="same cost"):
        study(sample(), a=MODEL, b=replace(MODEL, cost=2))


def test_unavailable_stresses_are_disclosed_without_relaxing_the_rule():
    result = study(sample(), b=replace(B, move=9))
    assert result["skipped_extra_cents"] == [2]
    assert [row["extra_cents"] for row in result["stress"]] == [1]


def test_inconsistent_recording_or_absent_forecasts_refuses_the_study():
    books, _, payouts = sample()
    with pytest.raises(ValueError, match="forecast"):
        study((books, (), payouts), b=MODEL)
    conflict = replace(books[0], at=START + timedelta(seconds=1), close=START + timedelta(minutes=8))
    with pytest.raises(ValueError, match="close"):
        study(([books[0], conflict] + books[1:], [], payouts))
    payouts[0] = replace(payouts[0], at=START + timedelta(seconds=1))
    with pytest.raises(ValueError, match="close"):
        study((books, [], payouts))


def test_a_late_failed_charge_delays_use_of_the_earlier_cohort():
    books, forecasts, outcomes = sample()
    calls = [Request(f"ok-{i}", f.ticker, f.at, 1, f) for i, f in enumerate(forecasts)]
    calls.append(Request("late", books[0].ticker, books[1].at, 12_000, None))
    result = study((books, RequestLog(tuple(calls)), outcomes), b=MODEL)
    assert [row["eligible_windows"] for row in result["windows"]] == [0, 2, 3]
    assert result["warmup"]["monitoring_cents"] == 2


def test_cli_displays_choice_cost_and_stress(tmp_path):
    other = ROOT / "examples/forecast.json"
    args = ["--demo", "--walk-forward", "3", "--compare", other]
    output = invoke(*args)
    assert "Warmup" in output and "monitoring" in output and "after setup" in output and "+2" in output
    data = invoke(*args, "--json")
    assert data["summary"] == study(synthetic(1), a=Rule("yes"), b=Rule("forecast", cost=1))["summary"]
    assert "SIM-" not in json.dumps(data)
    for extra in [["--decisions", "--json"], ["--explain"], ["--holdout-pct", "10"]]:
        invoke(*args, *extra, success=False)
    invoke("--demo", "--walk-forward", "3", success=False)
