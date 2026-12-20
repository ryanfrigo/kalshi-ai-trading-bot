"""Offline request accounting across books, outcomes and forecast sources."""

import json
from pathlib import Path

import pytest

from tests.test_paper_cli import BOOK, OUTCOME, PREDICTION, file, invoke, plan

START = "2031-03-01T00:59:59Z"
AFTER = "2031-03-01T01:00:01Z"
ATTEMPT = {
    "ticker": "SIM-X",
    "request_id": "LOCAL-1",
    "requested_at": START,
    "available_at": AFTER,
    "yes_pct": 70,
    "cost_microusd": 6200,
}
RETRY = {**ATTEMPT, "request_id": "LOCAL-0", "available_at": None, "yes_pct": None}
LATER = {
    **BOOK,
    "captured_at": "2031-03-01T01:00:02Z",
    "orderbook_fp": {"yes_dollars": [["0.5700", "5.00"]], "no_dollars": [["0.4100", "1.00"]]},
}


def lines(path: Path, *items):
    path.write_text("".join(json.dumps(row) + "\n" for row in items), encoding="utf-8")
    return path


def inputs(tmp_path, *requests):
    return [
        "--books", lines(tmp_path / "books.jsonl", BOOK, LATER),
        "--rule", file(tmp_path, plan(method="forecast", cost=9)),
        "--requests", lines(tmp_path / "private-source.jsonl", *(requests or [ATTEMPT])),
        "--outcomes", file(tmp_path, OUTCOME, "outcomes.jsonl"),
    ]


def test_one_answer_cannot_fill_an_earlier_quote_or_charge_two_requests(tmp_path):
    args = inputs(tmp_path)
    report = invoke(*args, "--json", "--decisions")
    first, second = report["rows"]
    assert first["reason"] == "missing" and first["cash_cents"] == 99999
    assert second["price_cents"] == 59 and second["filled"] == 1
    assert (first["forecast_cost_cents"], second["forecast_cost_cents"]) == (1, 0)
    billing = report["summary"]
    assert billing["billing"] == "per_request" and billing["requests"] == 1
    assert billing["forecast_cost_microusd"] == 6200 and billing["forecast_cost_cents"] == 1
    assert billing["net_cents"] == 38 and billing["net_microusd"] == 383800
    text = invoke(*args)
    assert "1 request" in text and "0.006200" in text and "replace" in text
    assert "LOCAL-1" not in json.dumps(report)
    assert "SIM-X" not in json.dumps(invoke(*args, "--json"))


def test_failed_request_and_retry_are_charged_once_when_estimates_match(tmp_path):
    alt = lines(tmp_path / "b.jsonl", ATTEMPT)
    args = inputs(tmp_path, RETRY, ATTEMPT)
    result = invoke(*args, "--compare-requests", alt, "--json")
    a, b = result["summary"], result["comparison"]
    assert a["requests"] == 2 and a["unanswered_requests"] == 1
    assert a["forecast_cost_cents"] == 2 and b["forecast_cost_cents"] == 1
    assert result["net_difference_cents"] == -1
    assert result["net_difference_microusd"] == -6200
    assert result["paired_forecasts"]["a_brier"] == result["paired_forecasts"]["b_brier"]


def test_requests_can_be_compared_to_simple_manual_or_model_estimates(tmp_path):
    args = inputs(tmp_path)
    manual = file(tmp_path, PREDICTION, "plain.jsonl")
    forward = invoke(*args, "--compare-forecasts", manual, "--json")
    reverse = invoke(*args[:4], *args[6:], "--forecasts", manual, "--compare-requests", args[5], "--json")
    assert forward["net_difference_cents"] == -reverse["net_difference_cents"]
    assert forward["comparison"]["forecast_cost_cents"] == 9
    assert forward["summary"] == reverse["comparison"]
    assert forward["paired_forecasts"]["scored_markets"] == 1


@pytest.mark.parametrize("change", [
    {"yes_pct": False}, {"yes_pct": 102}, {"request_id": "looks/like/a/path"},
    {"request_id": ""}, {"requested_at": AFTER, "available_at": START},
    {"available_at": "2020-01-01"}, {"available_at": None}, {"yes_pct": None},
    {"ticker": "UNKNOWN"}, {"cost_microusd": True}, {"cost_microusd": 2.2},
    {"cost_microusd": -1}, {"cost_microusd": 10**18}, {"cost_microusd": "600"},
    {"explanation": "should-not-print"},
])
def test_bad_request_refuses_without_identifiers_paths_or_content(tmp_path, change):
    error = invoke(*inputs(tmp_path, {**ATTEMPT, **change}), success=False)
    assert not any(x in error for x in ("private-source", "should-not-print", "SIM-X", "LOCAL-1"))
    assert "request" in error.lower()


def test_duplicate_request_ids_or_answers_are_ambiguous(tmp_path):
    for duplicate in [ATTEMPT, {**ATTEMPT, "request_id": "OTHER"}, {**RETRY, "request_id": "LOCAL-1"}]:
        error = invoke(*inputs(tmp_path, ATTEMPT, duplicate), success=False)
        assert "duplicate" in error.lower()


def test_incompatible_sources_and_unpriced_methods_are_rejected(tmp_path):
    args = inputs(tmp_path)
    manual = file(tmp_path, PREDICTION, "plain.jsonl")
    invoke(*args, "--forecasts", manual, success=False)
    invoke(*args, "--compare-requests", args[5], "--compare-forecasts", manual, success=False)
    invoke("--demo", "--requests", args[5], success=False)
    invoke(*args[:2], *args[4:], success=False)
    invoke(*args[:4], "--compare-requests", args[5], success=False)


def test_committed_same_estimate_example_preserves_depth_charges_and_accuracy():
    directory = Path(__file__).resolve().parents[1] / "examples" / "forecast_pair"
    args = [
        "--rule", directory.parent / "forecast.json",
        "--books", directory / "two_quotes.jsonl",
        "--requests", directory / "early.jsonl",
        "--compare-requests", directory / "late.jsonl",
        "--outcomes", directory / "outcomes.jsonl",
    ]
    result = invoke(*args, "--json")
    a, b = result["summary"], result["comparison"]
    assert a["trades"] == b["trades"] == a["requests"] == b["requests"] == 4
    assert (a["contracts"], b["contracts"]) == (20, 4)
    assert (a["net_cents"], b["net_cents"]) == (660, 52)
    assert result["net_difference_microusd"] == 6_080_000
    assert result["paired_forecasts"]["a_brier"] == result["paired_forecasts"]["b_brier"] == 0.19
    text = invoke(*args)
    assert "20 contracts" in text and "4 contracts" in text
    test = invoke(*args, "--holdout-from", "2031-03-03T00:59:00Z", "--json")["holdout"]
    assert (test["net_difference_cents"], test["difference_without_best_event_cents"]) == (104, -148)
