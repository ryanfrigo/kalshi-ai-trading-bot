"""Public synthetic fixtures for ambiguous event links in replay summaries."""

from datetime import timedelta

import pytest

from kalshi_toolbox.sim import replay, summarize
from kalshi_toolbox.sim.evidence import assess_coverage, concentration, paired_scores
from kalshi_toolbox.sim.replay import format_report
from tests.test_sim import T0, buy_yes, outcome, row
from tests.test_strategy_review import pairs


def test_spelling_variants_cannot_unlock_an_interval_or_count_as_separate_events():
    data = pairs()
    for trade in data[:3]:
        trade["event_ticker"] = "DEMO"
    for trade in data[3:6]:
        trade["event_ticker"] = "Demo"
    result = paired_scores(data)
    assert result == paired_scores(data[::-1])
    assert result["paired_n"] == 30 and result["entry_days"] == 10
    assert result["brier_gain"] == -0.04
    assert result["unlinked_pairs"] == 6
    assert (
        result["paired_events"]
        is result["paired_groups"]
        is result["largest_group_n"]
        is None
    )
    assert result["brier_gain_per_event"] is result["brier_gain_ci95"] is None
    assert not result["interval_available"]
    summary = {**result, "binary_settled": 30, "fills": 30}
    assess_coverage(summary)
    assert (
        summary["coverage_flags"] == ["unlinked_pairs"]
        and not summary["enough_to_judge"]
    )


@pytest.mark.parametrize(
    "other, groups", [("Demo-1", 9), ("Demo-10", 10), ("Demo_1", 10)]
)
def test_exact_links_and_distinct_identifiers_keep_their_original_weights(
    other, groups
):
    data = pairs()
    for trade in data[:3]:
        trade["event_ticker"] = "Demo-1"
    for trade in data[3:6]:
        trade["event_ticker"] = other
    result = paired_scores(data)
    assert result["paired_groups"] == result["paired_events"] == groups
    assert result["unlinked_pairs"] == 0
    assert result["interval_available"] == (groups == 10)


@pytest.mark.parametrize(
    "ignored", [{"how": "sold"}, {"won": None}, {"est_prob": None}]
)
def test_unpaired_rows_cannot_change_the_paired_comparison(ignored):
    data = pairs()
    other = dict(data[0], event_ticker="FICTIONAL-0", **ignored)
    assert paired_scores([other, *data]) == paired_scores(data)


def test_ambiguous_closed_event_does_not_hide_daily_concentration():
    data = [dict(t, pnl=0.50) for t in pairs(2)]
    data[-1]["event_ticker"] = "FICTIONAL-0"
    assert (
        concentration(data)
        == concentration(data[::-1])
        == {
            "closed_events": None,
            "closed_days": 2,
            "pnl_ex_best_day": 1.50,
            "pnl_ex_best_event": None,
        }
    )


async def test_replay_explains_why_event_estimates_are_unavailable():
    days = [
        (T0, [row("M-1", event_ticker="HARBOR")]),
        (T0 + timedelta(days=1), [row("M-2", day=1, event_ticker="harbor")]),
    ]
    result = await replay(days, buy_yes, {"M-1": outcome(1), "M-2": outcome(0)})
    report = summarize(result)
    assert report["paired_n"] == report["unlinked_pairs"] == 2
    assert report["paired_events"] is report["closed_events"] is None
    text = format_report(report)
    assert "missing or inconsistent" in text.lower()
    assert "Equal event weight" not in text and "Without the best event" not in text
