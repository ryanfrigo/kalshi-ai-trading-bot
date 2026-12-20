"""Forecast scores use the same binary labels on a stated set of fictional rows."""

import json
import math
from copy import deepcopy

import pytest

from kalshi_toolbox.agent.edge import brier_score, edge_report, edge_vs_book, log_loss
from kalshi_toolbox.agent.learnings import calibration_table
from kalshi_toolbox.agent.report import render_report


def row(p=0.4, won=True, price=0.25, **extra):
    return {
        "ts": "2026-03-01T12:00:00Z",
        "est_prob": p,
        "price": price,
        "outcome": {"won": won, "settled_time": "2026-03-02T11:00:00Z"},
        **extra,
    }


def report(rows):
    before = deepcopy(rows)
    data = edge_report(rows, date="2026-03-03")
    assert before == rows
    json.dumps(data, allow_nan=False)
    return data


def test_zero_through_one_have_equal_coverage_without_changing_the_policy_bands():
    rows = [row(p) for p in (0, 0.02, 0.499, 0.5, 0.85, 0.90, 0.95, 0.99, 1)]
    active = calibration_table(rows)
    data = report(rows)
    bands = data["calibration_table"]
    assert [b["n"] for b in bands] == [3, 1, 1, 1, 1, 2]
    assert bands[0]["bucket"] == "[0.00,0.50)" and bands[-1]["bucket"] == "[0.99,1.00]"
    assert bands[0]["predicted"] == 0.173
    assert sum(b["n"] for b in bands) == data["brier"]["n"] == data["log_loss"]["n"] == 9
    assert data["forecast_coverage"] == dict(
        total=9, valid=9, missing=0, invalid=0, invalid_outcomes=0, paired=9
    )
    assert calibration_table(rows) == active
    assert active[0]["lo"] == 0.5


@pytest.mark.parametrize(
    "p",
    [
        True,
        False,
        -1e-8,
        1.01,
        pytest.param(2**5000, id="huge-number"),
        math.inf,
        -math.inf,
        math.nan,
        "0.5",
        "nan",
        "wrong",
        [],
        {},
    ],
)
def test_malformed_forecast_cannot_inflate_scores_or_silently_hide_a_loss(p):
    rows = [row(0.75), row(p, won=False), row(None, won=False)]
    data = report(rows)
    assert data["brier"] == brier_score(rows) == {"n": 1, "value": 0.0625}
    assert data["log_loss"] == log_loss(rows)
    assert data["log_loss"]["value"] == pytest.approx(-math.log(0.75))
    assert data["forecast_coverage"] == dict(
        total=3, valid=1, missing=1, invalid=1, invalid_outcomes=0, paired=1
    )
    assert data["edge_vs_book"]["overall"]["realized_winrate"] == 0.3333
    assert data["calibration_table"][0]["n"] == 1
    assert brier_score(rows[1:]) is log_loss(rows[1:]) is None


@pytest.mark.parametrize("value", [None, 0, 1, "false", "yes", [], {}])
def test_only_binary_booleans_can_label_a_forecast_or_a_win(value):
    bad = row(won=value)
    assert brier_score([bad]) is log_loss([bad]) is None
    assert edge_vs_book([bad])["overall"] is None
    data = report([row() for _ in range(10)] + [bad])
    assert data["forecast_coverage"]["invalid_outcomes"] == 1
    assert data["entry_comparison"]["n"] == 10
    assert "BEATING" not in data["verdict"]


def test_non_mapping_outcome_is_neither_a_loss_nor_evidence_of_a_win():
    bad = dict(row(), outcome="false")
    data = report([bad])
    assert data["n_unknown"] == 1
    assert data["brier"] is data["log_loss"] is data["entry_comparison"] is None
    assert edge_vs_book([bad])["overall"] is brier_score([bad]) is log_loss([bad]) is None


def test_entry_comparison_uses_only_pairs_and_explains_the_difference():
    rows = [
        row(0.75, True, "0.50"),
        row(0.75, False, 0.25),
        row(None, True, 0.99),
        row(0.10, True, None),
    ]
    data = report(rows)
    assert data["brier"]["n"] == data["edge_vs_book"]["overall"]["n"] == 3
    assert data["forecast_coverage"]["paired"] == 2
    paired = data["entry_comparison"]
    assert paired["n"] == 2
    assert paired["forecast_brier"] == pytest.approx(0.3125)
    assert paired["entry_brier"] == pytest.approx(0.15625)
    assert paired["forecast_log_loss"] == pytest.approx(-math.log(0.75 * 0.25) / 2)
    assert paired["entry_log_loss"] == pytest.approx(-math.log(0.50 * 0.75) / 2)
    assert report(list(reversed(rows)))["entry_comparison"] == paired
    page = render_report(date=data["date"], equity=None, settle_summary={}, edge=data, policy=None)
    assert "Valid forecasts | 3 of 4" in page
    assert "Missing forecasts | 1" in page
    assert "same 2 trades" in page
    assert "| Entry price | 0.1562" in page
    assert "| Recorded forecast | 0.3125" in page
    assert "pre-trade" in page.lower()


@pytest.mark.parametrize(
    "price",
    [
        None,
        True,
        0,
        1,
        "50%",
        "1e-2",
        "0.4 ",
        math.inf,
        math.nan,
        -1,
        pytest.param(2**5000, id="huge-number"),
        [],
        {},
    ],
)
def test_invalid_prices_cannot_corrupt_the_comparison_or_the_raw_headline(price):
    rows = [row() for _ in range(10)] + [row(won=False, price=price, category=[], side={})]
    data = report(rows)
    assert data["entry_comparison"]["n"] == 10
    assert data["log_loss"]["n"] == 11
    assert data["edge_vs_book"]["overall"]["n"] == 10
    assert "BEATING" not in data["verdict"]


def test_one_missing_or_invalid_forecast_prevents_a_positive_headline():
    for missing in (None, True, "0.7"):
        data = report([row() for _ in range(10)] + [row(missing)])
        assert data["edge_vs_book"]["overall"]["n"] == 11
        assert "FORECAST REVIEW" in data["verdict"]


def test_log_loss_at_endpoints_is_symmetric_even_for_a_small_clip():
    for eps in (1e-15, 1e-25, 0.01):
        one = log_loss([row(1, False)], eps)
        zero = log_loss([row(0, True)], eps)
        assert one == zero
        assert one["value"] == pytest.approx(-math.log(eps))


@pytest.mark.parametrize("eps", [None, True, 0, -0.1, 0.5, 0.51, math.inf, math.nan, "0.001"])
def test_bad_clip_cannot_manufacture_a_score(eps):
    with pytest.raises(ValueError, match="eps"):
        log_loss([row()], eps)
