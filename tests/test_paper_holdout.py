"""The later slice must contain new events and no answer from a future record."""

from dataclasses import replace
from datetime import datetime, timedelta
import json

import pytest

from kalshi_toolbox.paper.study import Limits, evaluate, synthetic
from kalshi_toolbox.workbench import Rule
from tests.test_paper_cli import ROOT, file, invoke, plan
from tests.test_paper_study import BUY, T, forecast, paid, snap


def check(*args, **kwargs):
    from kalshi_toolbox.paper.holdout import check_holdout

    return check_holdout(*args, **kwargs)


@pytest.mark.parametrize("sample", range(1, 7))
def test_demo_matches_independent_fresh_ledgers(sample):
    inputs = synthetic(sample)
    a, b = Rule("yes"), Rule("forecast", cost=1)
    limits = Limits(cash=900, per_order=450, per_event=550)
    result = check(*inputs, rule=a, other=b, percent=25, limits=limits)
    assert result["split"]["cutoff"] == inputs[0][36].at.isoformat()
    for name, take in (("earlier", slice(0, 36)), ("holdout", slice(36, None))):
        subset = tuple(rows[take] for rows in inputs)
        for key, rule in (("summary", a), ("comparison", b)):
            assert result[name][key] == evaluate(*subset, rule=rule, limits=limits).summary
    for k, row in enumerate(result["stress"], 1):
        assert row["extra_move_cents"] == k
        for key, rule in (("summary", a), ("comparison", b)):
            moved = replace(rule, move=rule.move + k)
            expected = evaluate(*(rows[36:] for rows in inputs), rule=moved, limits=limits)
            assert row[key] == expected.summary
    assert len(result["stress"]) == 2


def test_one_event_may_have_late_legs_and_repeated_snapshots():
    books = [
        snap("OLD", 0, "A"),
        snap("OTHER", 1, "B"),
        snap("NEW", 2, "C"),
        snap("OLD", 3, "A"),
        snap("LATE", 4, "A"),
        snap("NEW", 5, "C"),
    ]
    forecasts = [forecast("OLD", 0), forecast("NEW", 1), forecast("NEW", 5)]
    outcomes = [paid("OLD"), paid("OTHER"), paid("LATE"), paid("NEW")]
    result = check(books, forecasts, outcomes, rule=Rule("forecast", cost=1), percent=25)
    assert result["split"]["omitted_later_snapshots"] == 2
    assert result["earlier"]["summary"]["events"] == 2
    assert result["earlier"]["summary"]["net_cents"] is None
    later = result["holdout"]["summary"]
    assert later["events"] == 1 and later["snapshots"] == 2
    assert later["reasons"] == {"missing": 1, "filled": 1}
    assert later["net_cents"] == 291 - 2
    assert "LATE" not in json.dumps(result)


def test_history_never_sees_settlements_at_or_after_cutoff():
    later = replace(
        snap("LATER", 0, "B"), at=T + timedelta(seconds=4000), close=T + timedelta(hours=2)
    )
    books = [snap("EARLY", 0, "A"), later]
    outcomes = [paid("EARLY", second=4000), paid("LATER", second=8000)]
    before = check(books, [], outcomes, rule=BUY, other=Rule("no"), cutoff=books[1].at)
    after = check(
        books,
        [],
        [replace(o, yes=False) for o in outcomes],
        rule=BUY,
        other=Rule("no"),
        cutoff=books[1].at,
    )
    assert before["earlier"] == after["earlier"]
    assert before["earlier"]["summary"]["net_cents"] is None
    assert before["earlier"]["net_difference_cents"] is None
    assert before["holdout"]["summary"]["net_cents"] == 291
    assert after["holdout"]["summary"]["net_cents"] == -209


def test_stress_replays_entry_decisions_and_can_remove_a_trade():
    books = [snap("PRE", 0, "PRE"), snap("NOW", 1, "NOW")]
    result = check(books, [], [paid("NOW")], rule=BUY, percent=50)
    assert result["holdout"]["summary"]["trades"] == 1
    assert result["stress"][0]["summary"]["trades"] == 0
    assert result["stress"][0]["summary"]["reasons"] == {"limit": 1}
    assert result["stress"][0]["summary"]["net_cents"] == 0


def test_paired_stress_omits_one_whole_contributing_event_including_request_costs():
    books = [
        snap("H", 0, "E0"),
        snap("X", 1, "E1"),
        snap("Y", 1, "E1"),
        snap("Z", 2, "E2"),
    ]
    outcomes = [paid("X"), paid("Y"), paid("Z", False)]
    # Rule B has no forecasts, pays once per evaluation and never enters.
    b = Rule("forecast", cost=1)
    result = check(books, [], outcomes, rule=BUY, other=b, cutoff=books[1].at)["holdout"]
    assert result["summary"]["net_cents"] == 373 and result["comparison"]["net_cents"] == -3
    assert result["net_difference_cents"] == 376
    assert result["difference_without_best_event_cents"] == -208
    reverse = check(books, [], outcomes, rule=b, other=BUY, cutoff=books[1].at)["holdout"]
    assert reverse["net_difference_cents"] == -376
    assert reverse["difference_without_best_event_cents"] == -584


def test_unresolved_holdout_suppresses_differences_for_both_directions():
    books = [snap("A", 0, "A"), snap("B", 1, "B")]
    for a, b in [(Rule("yes"), Rule("no", limit=1)), (Rule("no", limit=1), Rule("yes"))]:
        result = check(books, [], [], rule=a, other=b, percent=50)
        for item in (result["holdout"], *result["stress"]):
            assert (
                item["net_difference_cents"] is item["difference_without_best_event_cents"] is None
            )


def test_tied_event_debuts_do_not_split_across_the_boundary():
    books = [snap("A", 0, "A"), snap("B", 1, "B"), snap("C", 1, "C")]
    result = check(books, [], [], rule=BUY, percent=10)
    assert result["holdout"]["summary"]["events"] == 2
    assert result["earlier"]["summary"]["events"] == 1
    with pytest.raises(ValueError):
        check(books[1:], [], [], rule=BUY, percent=10)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"percent": 0},
        {"percent": True},
        {"percent": 100},
        {"percent": 20.0},
        {"percent": 25, "cutoff": T},
        {"cutoff": T},
        {"cutoff": T + timedelta(seconds=2)},
        {"cutoff": datetime(2031, 1, 1)},
        {"cutoff": "unknown"},
    ],
)
def test_invalid_or_empty_splits_are_rejected(kwargs):
    with pytest.raises(ValueError):
        check([snap("A", 0, "A"), snap("B", 1, "B")], [], [], rule=BUY, **kwargs)


def test_ignored_records_are_still_validated():
    books = [snap("A", 0, "A"), snap("B", 1, "B"), snap("A", 2, "A")]
    with pytest.raises(ValueError, match="Duplicate"):
        check(books + [books[-1]], [], [], rule=BUY, percent=50)
    with pytest.raises(ValueError, match="Unmatched"):
        check(books, [], [paid("UNKNOWN")], rule=BUY, percent=50)


def test_price_stress_is_never_silently_clamped():
    result = check(*synthetic(1), rule=BUY, other=Rule("no", move=9), percent=25)
    assert len(result["stress"]) == 1 and result["skipped_extra_moves_cents"] == [2]
    result = check(*synthetic(1), rule=Rule("yes", move=10), percent=25)
    assert not result["stress"] and result["skipped_extra_moves_cents"] == [1, 2]


def test_one_command_holdout_example_is_aggregate_only():
    args = ("--demo", "--holdout-pct", "25", "--compare", ROOT / "examples/forecast.json")
    result = invoke(*args, "--json")
    assert result["source"] == "fictional"
    assert result["split"]["cutoff"] == "2030-01-02T13:00:00+00:00"
    assert "SIM-" not in json.dumps(result) and "min_edge" not in json.dumps(result)
    assert result["holdout"]["summary"]["events"] == result["holdout"]["comparison"]["events"] == 12
    text = invoke(*args)
    assert "Holdout" in text and "Earlier" in text and "+2" in text and "paper only" in text
    assert "A minus B" in text and "without best" in text
    assert (
        invoke("--demo", "--holdout-from", "2030-01-02T14:00:00+01:00", "--json")["holdout"][
            "summary"
        ]
        == result["holdout"]["summary"]
    )


def test_cli_fails_closed_on_incompatible_requests(tmp_path):
    invoke("--demo", "--holdout-pct", "5", "--json", "--decisions", success=False)
    invoke("--demo", "--holdout-from", "2030-01-01", success=False)
    invoke("--demo", "--holdout-pct", "0", success=False)
    invoke("--demo", "--holdout-pct", "5", "--holdout-from", T.isoformat(), success=False)
    text = invoke("--demo", "--holdout-pct", "25", "--rule", file(tmp_path, plan(move=10)))
    assert "skipped" in text.lower()
