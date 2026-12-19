"""Synthetic replay checks, including publication boundaries and timing."""

import json
import re
import stat
from datetime import timedelta, timezone

import pytest

from kalshi_toolbox.sim import commands, replay, summarize
from kalshi_toolbox.sim.evidence import assess_coverage, paired_scores
from kalshi_toolbox.sim.review import render_review, write_review
from kalshi_toolbox.data.outcomes import load_outcomes, parse_outcome, save_outcomes
from kalshi_toolbox.utils.fees import taker_fee
from tests.test_sim import T0, buy_yes, outcome, row, write_day


def pairs(days=10):
    return [
        {
            "opened": (T0 + timedelta(days=d)).isoformat(),
            "closed": (T0 + timedelta(days=d + 1)).isoformat(),
            "price": 0.5,
            "est_prob": 0.7,
            "how": "settled",
            "won": d % 2 == 0,
            "event_ticker": f"fictional-{d}",
        }
        for d in range(days)
        for _ in range(3)
    ]


def test_paired_day_bootstrap_is_reproducible_and_keeps_trades_together():
    scores = paired_scores(pairs())
    assert scores == paired_scores(pairs())
    assert scores["brier_book"] == 0.25
    assert scores["brier_model"] == 0.29
    assert scores["brier_gain"] == -0.04
    lo, hi = scores["brier_gain_ci95"]
    # Day clusters have identical outcomes within a day. They move as a unit.
    assert lo <= -0.12 and hi >= 0.04
    assert scores["paired_n"] == 30 and scores["entry_days"] == 10
    assert scores["interval_available"]


def test_repeating_one_day_does_not_unlock_an_interval():
    assert paired_scores(pairs(1) * 100)["brier_gain_ci95"] is None
    assert paired_scores(pairs()[:-1])["brier_gain_ci95"] is None
    assert paired_scores([])["brier_gain"] is None


def test_one_event_repeated_across_many_days_is_one_group():
    scores = paired_scores([dict(t, event_ticker="same") for t in pairs()])
    assert scores["paired_events"] == scores["paired_groups"] == 1
    assert scores["largest_group_n"] == scores["paired_n"] == 30
    assert scores["entry_days"] == 10 and not scores["interval_available"]
    assert scores["brier_gain_ci95"] is None


def test_day_and_event_linkages_are_transitive_and_order_invariant():
    data = pairs(12)
    data[2]["event_ticker"] = data[3]["event_ticker"]
    data[5]["event_ticker"] = data[6]["event_ticker"]
    result = paired_scores(data)
    assert result["paired_events"] == 12
    assert result["paired_groups"] == 10 and result["largest_group_n"] == 9
    assert result["interval_available"] and result == paired_scores(data[::-1])
    data[8]["event_ticker"] = data[9]["event_ticker"]
    assert paired_scores(data)["paired_groups"] == 9
    assert not paired_scores(data)["interval_available"]


def test_equal_event_weight_can_reverse_the_apparent_forecast_advantage():
    wins = [dict(pairs()[0], event_ticker="FERRY") for _ in range(5)]
    one_loss = dict(pairs()[3], event_ticker="TRAIN")
    result = paired_scores([*wins, one_loss])
    assert result["paired_n"] == 6 and result["paired_events"] == 2
    assert result["brier_gain"] == 0.09333
    assert result["brier_gain_per_event"] == -0.04
    assert result["brier_gain_ci95"] is None


@pytest.mark.parametrize("event", [None, "", "  ", " trailing", "has space", {}, 3])
def test_missing_event_labels_keep_raw_scores_and_hide_group_estimates(event):
    data = pairs()
    data[-1]["event_ticker"] = event
    result = paired_scores(data)
    assert result["brier_gain"] == -0.04 and result["unlinked_pairs"] == 1
    assert result["brier_gain_per_event"] is result["brier_gain_ci95"] is None
    assert result["paired_events"] is result["paired_groups"] is result["largest_group_n"] is None
    summary = {**result, "binary_settled": 30, "fills": 30}
    assess_coverage(summary)
    assert summary["coverage_flags"] == ["unlinked_pairs"] and not summary["enough_to_judge"]


@pytest.mark.parametrize(
    "gap", ["missing_days", "open", "unreadable_snapshots", "invalid_outcomes"]
)
def test_sample_size_does_not_override_missing_evidence(gap):
    summary = {**paired_scores(pairs()), "binary_settled": 30, "fills": 30}
    assess_coverage(summary)
    assert summary["enough_to_judge"]
    summary[gap] = 1
    assess_coverage(summary)
    assert summary["interval_available"] and not summary["enough_to_judge"]
    assert summary["coverage_flags"] == [gap]


def test_explicit_endpoints_and_bad_cache_lines_count_as_gaps(tmp_path, monkeypatch):
    write_day(tmp_path, 1, [row(day=1)])
    monkeypatch.setattr(commands, "load_decide", lambda _: buy_yes)
    path = tmp_path / "outcomes.jsonl"
    path.write_text("not-json\n")
    output = []
    rc = commands.run_backtest(
        "ignored",
        str(tmp_path),
        start="20300101",
        end="20300103",
        as_json=True,
        fetch=False,
        out=output.append,
    )
    assert rc == 0
    s = json.loads(output[0])["summary"]
    assert s["missing_days"] == 2 and s["window_days"] == 3
    assert s["invalid_outcomes"] == 1
    assert set(s["coverage_flags"]) == {"open", "missing_days", "invalid_outcomes"}
    assert path.read_text() == "not-json\n"


@pytest.mark.parametrize(
    "start,end",
    [
        ("20300103", "20300102"),
        ("20300229", ""),
        ("2030-01-01", ""),
        ("", "bogus"),
        ("", "2030W011"),
        ("203001", ""),
    ],
)
def test_invalid_bounds_stop_before_strategy_import(start, end):
    errors = []
    assert commands.run_backtest("missing", start=start, end=end, out=errors.append) == 1
    assert "YYYYMMDD" in errors[0]


@pytest.mark.parametrize("different", [outcome(0.0), outcome(1.0, day=6)])
def test_conflicting_outcomes_refuse_a_verdict_or_append(tmp_path, monkeypatch, different):
    path = tmp_path / "outcomes.jsonl"
    original = json.dumps({"ticker": "M-1", **outcome(1.0)})
    path.write_text(original)
    save_outcomes(path, {"M-1": outcome(1.0)})
    assert path.read_text() == original
    with pytest.raises(ValueError, match="Conflicting"):
        save_outcomes(path, {"M-0": outcome(1.0), "M-1": different})
    assert path.read_text() == original
    path.write_text(original + "\n" + json.dumps({"ticker": "M-1", **different}))
    with pytest.raises(ValueError, match="Conflicting"):
        load_outcomes(path)
    write_day(tmp_path, 0, [row()])
    monkeypatch.setattr(commands, "load_decide", lambda _: buy_yes)
    messages = []
    assert commands.run_backtest("ignored", str(tmp_path), fetch=False, out=messages.append) == 1
    assert "conflicting" in messages[0]


def test_outcome_cannot_contradict_binary_result(tmp_path):
    path = tmp_path / "outcomes.jsonl"
    path.write_text(json.dumps({"ticker": "X", **outcome(1.0), "result": "no"}))
    assert load_outcomes(path) == {}
    assert (
        parse_outcome(
            {
                "status": "finalized",
                "result": "yes",
                "settlement_ts": T0.isoformat(),
                "settlement_value_dollars": "0",
            }
        )
        is None
    )


def test_price_baseline_has_no_improvement_on_identical_predictions():
    data = [dict(r, est_prob=r["price"]) for r in pairs()]
    result = paired_scores(data)
    assert result["brier_gain"] == 0 and result["brier_gain_ci95"] == [0, 0]


def test_pairs_require_strict_time_order_and_group_across_time_zones():
    same_day = pairs(1)
    same_day[0]["opened"] = T0.astimezone(timezone(timedelta(hours=12))).isoformat()
    assert paired_scores(same_day)["entry_days"] == 1
    same_day[0]["closed"] = T0.isoformat()
    with pytest.raises(ValueError, match="follow entry"):
        paired_scores(same_day)


async def test_scalar_settlements_affect_return_but_never_become_binary_wins():
    result = await replay([(T0, [row()])], buy_yes, {"M-1": outcome(0.5)})
    s = summarize(result)
    assert s["closed_pnl"] == 0.83 and s["settled_fees"] == 0.17
    assert s["settled"] == 1 and s["settled_contracts"] == 10
    assert s["paired_n"] == s["binary_settled"] == 0
    assert "win_rate" not in s and "brier_model" not in s
    assert "scalar" in commands.format_report(s)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0, -1])
async def test_impossible_bankroll_is_refused(value):
    with pytest.raises(ValueError):
        await replay([], buy_yes, cash=value)


def test_strategy_cannot_rewrite_quote_or_see_next_day_on_replay(tmp_path, monkeypatch):
    calls = []

    def decide(market):
        calls.append(market["ts"])
        market["yes_ask"] = 0.01
        return {"side": "yes", "est_prob": 0.6}

    async def fetch(tickers):
        assert len(calls) == 2
        return {"M-1": outcome(1)}

    for d in [0, 2]:
        write_day(tmp_path, d, [row(day=d), row(day=d)])
    monkeypatch.setattr(commands, "load_decide", lambda _: decide)
    monkeypatch.setattr(commands, "_fetch", fetch)
    output = []
    commands.run_backtest("ignored", str(tmp_path), as_json=True, out=output.append)
    data = json.loads(output[0])
    assert data["trades"][0]["price"] == 0.40
    assert data["summary"]["missing_days"] == 1
    assert calls == [row(day=d)["ts"] for d in [0, 2]]


def test_out_of_order_snapshots_are_refused(tmp_path):
    files = [write_day(tmp_path, d, [row(day=d)]) for d in (1, 0)]
    with pytest.raises(ValueError, match="strictly increasing"):
        commands.prefilter(files, buy_yes)


async def test_python_replay_also_refuses_reversed_time():
    with pytest.raises(ValueError, match="strictly increasing"):
        await replay([(T0, []), (T0 - timedelta(days=1), [])], buy_yes)


@pytest.mark.parametrize("rows", [[], [row(ts=None)], [row(day=2)], [row(), row(day=1)]])
def test_inconsistent_capture_is_a_gap(tmp_path, rows):
    def should_not_run(_):
        pytest.fail("strategy saw a corrupt capture")

    assert commands.prefilter([write_day(tmp_path, 0, rows)], should_not_run) == []


@pytest.mark.parametrize(
    "value, ts",
    [
        (True, T0.isoformat()),
        (1, "sometime"),
        (0, None),
        (1, "2030-01-01"),
        (1, "2030-01-01T13:03:20"),
    ],
)
def test_cache_and_exchange_reject_unknown_settlement_times_or_boolean_payouts(tmp_path, value, ts):
    line = {"ticker": "A", "yes_value": value, "settled_ts": ts}
    path = tmp_path / "outcomes.jsonl"
    path.write_text(json.dumps(line))
    assert load_outcomes(path) == {}
    assert (
        parse_outcome(
            {"status": "finalized", "settlement_ts": ts, "settlement_value_dollars": value}
        )
        is None
    )


@pytest.mark.parametrize("rate", [True, float("inf"), float("nan"), -0.1])
def test_invalid_fees_are_never_credits(rate):
    with pytest.raises(ValueError):
        taker_fee(10, 0.4, rate)


def test_all_damaged_corpus_never_produces_a_zero_result(tmp_path, monkeypatch):
    monkeypatch.setattr(commands, "load_decide", lambda _: buy_yes)
    (tmp_path / "markets_20300101.jsonl.gz").write_bytes(b"damaged")
    path = tmp_path / "empty.html"
    assert commands.run_backtest("ignored", str(tmp_path), html=str(path), fetch=False) == 1
    assert not path.exists()


def payload(text):
    return json.loads(
        re.search(r'<script id="data" type="application/json">(.*?)</script>', text)[1]
    )


async def test_html_is_numeric_only_and_does_not_copy_strategy_order_or_source(tmp_path):
    hostile = "CANARY</script><img src=x>"
    result = await replay([(T0, [row(cat=hostile)])], buy_yes, {"M-1": outcome(1)})
    result.trades[0]["ticker"] = hostile
    result.refused[hostile] = 1
    result.equity_curve[1] = (hostile, 1010.0)
    summary = summarize(result)
    html = render_review([(result, summary)])
    assert "CANARY" not in html and "https://" not in html and "http://" not in html
    assert "default-src 'none'" in html
    assert payload(html)["seed"] is None
    assert payload(html)["runs"][0]["closed_pnl"] == 5.83
    with pytest.raises(ValueError, match="non-numeric"):
        render_review([(result, dict(summary, fees=hostile))])
    with pytest.raises(ValueError):
        render_review([(result, dict(summary, fees=float("nan")))])


def test_demo_review_is_private_and_reproducible(tmp_path):
    path = tmp_path / "x" / "demo.html"
    for i in range(2):
        commands.run_demo(days=8, seed=42, quiet=True, out=lambda _: None, html=str(path))
        if not i:
            first = path.read_bytes()
    assert first == path.read_bytes()
    data = payload(first.decode())
    assert data["seed"] == 42 and len(data["runs"]) == 2
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


async def test_html_leaves_other_files_and_symlinks_intact(tmp_path):
    result = await replay([], buy_yes)
    runs = [(result, summarize(result))]
    existing = tmp_path / "original.html"
    existing.write_text("mine")
    link = tmp_path / "link.html"
    link.symlink_to(existing)
    for path in [tmp_path / "test.py", existing, link]:
        with pytest.raises(ValueError):
            write_review(str(path), runs)
    assert existing.read_text() == "mine" and link.is_symlink()


async def test_private_export_cannot_replace_a_synthetic_example(tmp_path):
    result = await replay([], buy_yes)
    runs = [(result, summarize(result))]
    path = tmp_path / "demo.html"
    write_review(str(path), runs * 2, seed=42)
    previous = path.read_bytes()
    with pytest.raises(ValueError, match="matching"):
        write_review(str(path), runs)
    assert path.read_bytes() == previous


def test_backtest_html_and_json_are_independent(tmp_path, monkeypatch):
    write_day(tmp_path, 0, [row("PRIVATE", cat="PRIVATE")])
    path = tmp_path / "replay.html"
    monkeypatch.setattr(commands, "load_decide", lambda _: buy_yes)
    output = []
    commands.run_backtest(
        "PRIVATE", str(tmp_path), fetch=False, as_json=True, out=output.append, html=str(path)
    )
    assert json.loads("".join(output))["open"][0]["ticker"] == "PRIVATE"
    assert "PRIVATE" not in path.read_text()
    assert payload(path.read_text())["runs"][0]["open"] == 1
