"""Score independent forecast streams on the same quotes, even when fills differ."""

from dataclasses import replace
from datetime import timedelta
import json

import pytest

from kalshi_toolbox.paper.holdout import check_holdout
from kalshi_toolbox.paper.study import Limits, evaluate, synthetic
from kalshi_toolbox.workbench import Rule
from tests.test_paper_cli import BOOK, OUTCOME, PREDICTION, ROOT, file, invoke, plan
from tests.test_paper_study import BUY, T, forecast, paid, snap

RULE = Rule("forecast", cost=1)


def paired(*args, **kwargs):
    from kalshi_toolbox.paper.study import compare_forecasts

    return compare_forecasts(*args, **kwargs)


def test_first_common_quote_replaces_an_earlier_single_observation():
    books = [snap(second=0), snap(second=2), snap(second=3)]
    a = [forecast(second=1, yes_pct=80), forecast(second=0, yes_pct=10)]
    b = [forecast(second=2, yes_pct=60), forecast(second=3, yes_pct=100)]
    scores = paired(books, a, b, [paid()])
    assert scores["a_brier"] == 0.04
    assert scores["b_brier"] == 0.16
    assert scores["midpoint_brier"] == 0.3721
    assert scores["scored_markets"] == scores["scored_events"] == 1
    assert scores["matched_markets"] == 1
    assert scores["a_only"] == 0
    assert "SIM" not in json.dumps(scores)


def test_coverage_counts_stale_disjoint_unavailable_and_pending_once_each():
    books = [snap(t, 0) for t in ("A", "B", "C", "D", "E")]
    books += [snap("F", 0, book=None), snap("D", 2), snap("B", 4)]
    a = [forecast("A", -1), forecast("C", -2), forecast("D"), forecast("E"), forecast("F")]
    b = [forecast("B"), forecast("C", 1), forecast("D", 2), forecast("E"), forecast("F")]
    scores = paired(books, a, b, [paid("A")], limits=Limits(forecast_age=1))
    assert scores["matched_markets"] == 1
    assert scores["a_only"] == scores["b_only"] == scores["different_times"] == 1
    assert scores["neither"] == 2
    assert scores["scored_markets"] == scores["scored_events"] == 0
    assert scores["a_brier"] is scores["b_brier"] is scores["midpoint_brier"] is None


def test_shared_event_and_extreme_probabilities_are_counted_exactly():
    books = [snap("A"), snap("B"), snap("C")]
    a = [forecast("A", 0, 0), forecast("B", 0, 100), forecast("C")]
    b = [forecast("A", 0, 100), forecast("B", 0, 0), forecast("C")]
    scores = paired(books, a, b, [paid("A", False), paid("B")])
    assert scores["matched_markets"] == 3
    assert scores["scored_events"] == 1 and scores["scored_markets"] == 2
    assert scores["a_brier"] == 0.0 and scores["b_brier"] == 1.0


@pytest.mark.parametrize("sample", range(1, 7))
def test_latency_control_has_equal_matched_scores_and_keeps_every_miss(sample):
    books, forecasts, outcomes = synthetic(sample)
    a = [replace(p, yes_pct=50) for p in forecasts]
    b = [replace(p, at=p.at + timedelta(seconds=int(i % 4 == 0))) for i, p in enumerate(a, 1)]
    report = check_holdout(
        books, a, outcomes, rule=RULE, other=RULE, other_forecasts=iter(b), percent=25
    )
    assert report["earlier"]["paired_forecasts"]["matched_markets"] == 27
    scores = report["holdout"]["paired_forecasts"]
    assert scores["scored_events"] == scores["matched_markets"] == 9
    assert scores["a_only"] == 3
    assert scores["a_brier"] == scores["b_brier"] == 0.25
    for window in (report["holdout"], *report["stress"]):
        left = replace(RULE, move=window.get("extra_move_cents", 0))
        assert (
            window["summary"] == evaluate(books[-12:], a[-12:], outcomes[-12:], rule=left).summary
        )
        assert window["comparison"]["reasons"]["missing"] == 3
        assert window["comparison"]["forecast_cost_cents"] == 12


def test_future_answers_and_pre_cutoff_answers_cannot_cross_the_boundary():
    books = [snap("EARLY", 0, "EARLY"), snap("LATE", 1, "LATE")]
    a = [forecast("EARLY"), forecast("LATE", 1)]
    b = [forecast("EARLY", 1), forecast("LATE", 0)]
    report = check_holdout(
        books,
        a,
        [paid("EARLY"), paid("LATE")],
        rule=RULE,
        other=RULE,
        other_forecasts=b,
        cutoff=T + timedelta(seconds=1),
    )
    for name in ("earlier", "holdout"):
        assert report[name]["paired_forecasts"]["a_only"] == 1
        assert report[name]["comparison"]["reasons"] == {"missing": 1}
    with pytest.raises(ValueError, match="Duplicate"):
        check_holdout(books, a, rule=RULE, other=RULE, other_forecasts=b + b, percent=50)
    with pytest.raises(ValueError, match="forecast"):
        check_holdout(books, a, rule=RULE, other=BUY, other_forecasts=b, percent=50)


def args_for(tmp_path):
    return [
        "--books",
        file(tmp_path, BOOK, "books.jsonl"),
        "--outcomes",
        file(tmp_path, OUTCOME, "outcomes.jsonl"),
        "--rule",
        ROOT / "examples/forecast.json",
        "--forecasts",
        file(tmp_path, PREDICTION, "a.jsonl"),
        "--compare-forecasts",
        file(tmp_path, dict(PREDICTION, yes_pct=20), "b.jsonl"),
    ]


def test_cli_reuses_the_rule_until_a_second_cost_is_explicit(tmp_path):
    args = args_for(tmp_path)
    out = invoke(*args, "--json")
    assert out["comparison_rule"] == out["rule"]
    assert out["summary"]["net_cents"] == 290 and out["comparison"]["net_cents"] == -1
    assert out["paired_forecasts"]["b_brier"] == 0.64
    assert "SIM-X" not in json.dumps(out)
    alt = file(tmp_path, plan(method="forecast", cost=3))
    detail = invoke(*args, "--compare", alt, "--json", "--decisions")
    assert detail["rows"][0]["forecast_pct"] == 70
    assert detail["comparison_rows"][0]["forecast_pct"] == 20
    assert detail["comparison"]["forecast_cost_cents"] == 3
    assert "Matched" in invoke(*args)


def test_cli_rejects_incompatible_inputs_and_unknown_tickers(tmp_path):
    args = args_for(tmp_path)
    invoke("--demo", *args[-2:], success=False)
    invoke(*args[:6], *args[-2:], success=False)
    invoke(*args[:4], *args[6:], success=False)
    invoke(*args, "--compare", file(tmp_path, plan()), success=False)
    bad = file(tmp_path, dict(PREDICTION, ticker="UNKNOWN"), "sensitive.jsonl")
    err = invoke(*args[:-1], bad, success=False)
    assert "Unmatched" in err and "UNKNOWN" not in err and "sensitive" not in err


def test_fictional_late_answer_example_and_swapped_labels():
    folder = ROOT / "examples/forecast_pair"
    args = [
        "--books",
        folder / "books.jsonl",
        "--outcomes",
        folder / "outcomes.jsonl",
        "--rule",
        ROOT / "examples/forecast.json",
    ]
    left, right = folder / "a.jsonl", folder / "b.jsonl"

    def run(a, b, *extra):
        return invoke(*args, "--forecasts", a, "--compare-forecasts", b, "--json", *extra)

    simple = run(left, right)
    assert simple["summary"]["forecast_brier"] == 0.19
    assert simple["comparison"]["forecast_brier"] == 0.09
    score = simple["paired_forecasts"]
    assert score["a_brier"] == score["b_brier"] == 0.09
    assert score["matched_markets"] == 3 and score["a_only"] == 1
    assert simple["net_difference_cents"] == -209
    reverse = run(right, left)
    assert reverse["summary"] == simple["comparison"]
    assert reverse["net_difference_cents"] == 209
    assert reverse["paired_forecasts"]["b_only"] == 1
    split = run(left, right, "--holdout-pct", "50")
    assert split["earlier"]["paired_forecasts"]["scored_markets"] == 2
    # The default cutoff is exactly the third capture. Both estimates there
    # arrived a second earlier, so neither belongs in the test window.
    assert split["holdout"]["paired_forecasts"]["scored_markets"] == 0
    assert split["holdout"]["paired_forecasts"]["neither"] == 1
    fixed = run(left, right, "--holdout-from", "2031-03-03T00:59:00Z")
    assert fixed["holdout"]["paired_forecasts"]["scored_markets"] == 1
    assert fixed["holdout"]["summary"]["trades"] == 2
    assert split["holdout"]["net_difference_cents"] == -209
    assert all("paired_forecasts" not in r for r in split["stress"])


def test_no_joint_settlement_exposes_neither_scores_nor_local_identifiers(tmp_path):
    args = args_for(tmp_path)
    del args[2:4]
    out = invoke(*args)
    assert "Paired scores withheld" in out and "SIM-X" not in out
    pending = invoke(*args, "--json")
    assert pending["paired_forecasts"]["matched_markets"] == 1
    assert pending["net_difference_cents"] is None
    assert pending["paired_forecasts"]["a_brier"] is None
    assert pending["paired_forecasts"]["b_brier"] is None
