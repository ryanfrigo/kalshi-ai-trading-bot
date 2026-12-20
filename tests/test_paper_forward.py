"""Prospective paper decisions. Every example is synthetic and offline."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os

import pytest

from kalshi_toolbox.paper import forward
from kalshi_toolbox.paper.forecasts import Request, RequestLog
from kalshi_toolbox.paper.strategy import Strategy
from kalshi_toolbox.paper.study import (
    Limits, differences, evaluate, synthetic,
)
from kalshi_toolbox.workbench import Rule

NOW = datetime(2031, 1, 1, 12, tzinfo=timezone.utc)
CLOSE = NOW + timedelta(hours=1)
AFTER = CLOSE + timedelta(hours=1)
RULE = Rule("yes", limit=99)


def window(sample=1):
    books, forecasts, outcomes = synthetic(sample)
    def at(i):
        return NOW - timedelta(seconds=50 - i)
    return (
        [replace(s, at=at(i), close=CLOSE, event=f"GROUP-{i // 4}") for i, s in enumerate(books)],
        [replace(f, at=at(i)) for i, f in enumerate(forecasts)],
        [replace(r, at=CLOSE + timedelta(seconds=i)) for i, r in enumerate(outcomes)],
    )


@pytest.fixture
def receipt(tmp_path):
    return tmp_path / "decisions.json"


@pytest.mark.parametrize("sample", range(1, 7))
@pytest.mark.parametrize("itemized", [False, True])
def test_pair_matches_direct_replay_and_stresses(receipt, sample, itemized):
    books, forecasts, outcomes = window(sample)
    source = forecasts
    if itemized:
        source = RequestLog(tuple(
            Request(f"attempt-{i}", f.ticker, f.at, (i + 1) * 111, f if i % 3 else None)
            for i, f in enumerate(forecasts)
        ))
    a = Rule("forecast", cost=1, move=1)
    b = Rule("no", size=2, limit=71)
    limits = Limits(cash=5700, per_order=300, per_event=480)
    saved = forward.freeze(receipt, books, source, rule=a, other=b, limits=limits, simulated_at=NOW)
    assert saved["sha256"] == hashlib.sha256(receipt.read_bytes()).hexdigest()
    assert saved["markets"] == 48 and saved["events"] == 12
    assert saved["source"] == "fictional" and "net_cents" not in json.dumps(saved)
    if os.name == "posix":
        assert receipt.stat().st_mode & 0o077 == 0
    report = forward.score(receipt, saved["sha256"], reversed(outcomes), simulated_at=AFTER)
    assert report["source"] == "fictional" and report["status"] == "complete"
    assert "SIM-" not in json.dumps(report) and "GROUP-" not in json.dumps(report)
    assert [row["extra_cents"] for row in report["scenarios"]] == [0, 1, 2]
    for move, row in enumerate(report["scenarios"]):
        first, second = [
            evaluate(books, source, outcomes, rule=replace(r, move=r.move + move), limits=limits)
            for r in (a, b)
        ]
        for key, expected in (("A", first), ("B", second)):
            for metric in ("net_cents", "closed_pnl_cents", "fees_cents", "contracts", "trades",
                           "forecast_cost_cents", "without_best_event_cents", "ending_cash_cents"):
                assert row[key][metric] == expected.summary[metric]
        for k, value in differences(first, second, stress=True).items():
            assert row[k] == value


def test_no_callback_during_scoring_even_with_partial_outcomes(receipt):
    books, forecasts, outcomes = window()
    books[-1] = replace(books[-1], book=None)
    calls = []
    def decide(market):
        assert "outcome" not in market
        calls.append(market["ticker"])
        return None

    saved = forward.freeze(receipt, books, forecasts, rule=Strategy(decide, forecasts=True, cost=2),
                           simulated_at=NOW)
    assert len(calls) == 47
    raw = receipt.read_bytes()
    partial = forward.score(receipt, saved["sha256"], outcomes[:-1], simulated_at=AFTER)
    assert partial["status"] == "pending" and partial["missing"] == 1
    assert partial["scenarios"] == [] and "net" not in json.dumps(partial)
    result = forward.score(receipt, saved["sha256"], outcomes, simulated_at=AFTER)
    assert result["scenarios"][0]["A"]["net_cents"] == -94
    assert len(calls) == 47 and receipt.read_bytes() == raw


def test_exclusive_creation_checks_before_calling_strategy(receipt):
    receipt.write_bytes(b"existing")
    books, _, _ = window()
    with pytest.raises(ValueError):
        forward.freeze(receipt, books, rule=Strategy(lambda _: pytest.fail("ran")), simulated_at=NOW)
    assert receipt.read_bytes() == b"existing"


@pytest.mark.parametrize("kind", ["future_quote", "closed", "future_answer", "future_request",
                                  "inconsistent_close", "naive", "duplicate"])
def test_impossible_evidence_never_creates_a_file(receipt, kind):
    books, forecasts, _ = window()
    when = NOW
    if kind == "future_quote":
        books[-1] = replace(books[-1], at=NOW + timedelta(seconds=1))
    elif kind == "closed":
        when = CLOSE
    elif kind == "future_answer":
        forecasts[0] = replace(forecasts[0], at=AFTER)
    elif kind == "future_request":
        forecasts = RequestLog((Request("late", books[0].ticker, AFTER, 1, None),))
    elif kind == "inconsistent_close":
        books.append(replace(books[0], at=NOW, close=AFTER))
    elif kind == "naive":
        when = NOW.replace(tzinfo=None)
    else:
        books.append(books[-1])
    with pytest.raises(ValueError):
        forward.freeze(receipt, books, forecasts, rule=Rule("forecast"), simulated_at=when)
    assert not receipt.exists()


@pytest.mark.parametrize("kind", ["early", "future", "unknown", "duplicate", "wrong_hash", "edit", "bad_hash"])
def test_invalid_outcome_or_changed_file_rejected(receipt, kind):
    books, _, outcomes = window()
    digest = forward.freeze(receipt, books, rule=RULE, simulated_at=NOW)["sha256"]
    if kind == "early":
        outcomes[0] = replace(outcomes[0], at=CLOSE - timedelta(seconds=1))
    if kind == "future":
        outcomes[0] = replace(outcomes[0], at=AFTER + timedelta(seconds=1))
    if kind == "unknown":
        outcomes[0] = replace(outcomes[0], ticker="UNPLANNED")
    if kind == "duplicate":
        outcomes.append(outcomes[-1])
    if kind == "wrong_hash":
        digest = "a" * 64
    if kind == "bad_hash":
        digest = digest[:8]
    if kind == "edit":
        with receipt.open("ab") as f:
            f.write(b" ")
    with pytest.raises(ValueError):
        forward.score(receipt, digest, outcomes, simulated_at=AFTER)


@pytest.mark.parametrize("change", [
    "bool", "price", "fee", "cost", "duplicate", "other", "side", "empty",
    "move", "extra", "fewer", "limit", "coverage", "clock", "version", "missing",
])
def test_invalid_receipt_is_rejected_even_with_a_matching_digest(receipt, change):
    books, _, outcomes = window()
    forward.freeze(receipt, books, rule=RULE, simulated_at=NOW)
    doc = json.loads(receipt.read_bytes())
    base = doc["scenarios"][0]
    lots = base["A"]["fills"]
    if change == "bool":
        lots[0]["filled"] = True
    if change == "price":
        lots[0]["price_cents"] = 0
    if change == "fee":
        lots[0]["fee_cents"] = -1
    if change == "cost":
        base["A"]["costs"]["GROUP-0"] = -999
    if change == "duplicate":
        lots.append(lots[0])
    if change == "other":
        lots[0]["ticker"] = "OTHER"
    if change == "side":
        lots[0]["side"] = "both"
    if change == "empty":
        doc["markets"] = {}
    if change == "move":
        doc["moves"]["A"] = False
    if change == "extra":
        base["extra_cents"] = 2
    if change == "fewer":
        doc["scenarios"].pop()
    if change == "limit":
        doc["limits"]["per_event"] = 1
    if change == "coverage":
        doc["markets"].pop(outcomes[-1].ticker)
    if change == "clock":
        doc["recorded_at"] = AFTER.isoformat()
    if change == "version":
        doc["version"] = True
    if change == "missing":
        base.pop("A")
    receipt.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        forward.score(receipt, hashlib.sha256(receipt.read_bytes()).hexdigest(), outcomes, simulated_at=AFTER)


def test_distinct_forecasts_keep_both_costs_and_truncate_high_moves(receipt):
    books, forecasts, outcomes = window()
    a = Rule("forecast", cost=1, move=9)
    b = Rule("forecast", cost=2)
    other = [replace(f, yes_pct=100 - f.yes_pct) for f in forecasts]
    saved = forward.freeze(receipt, books, forecasts, rule=a, other=b, other_forecasts=other,
                           simulated_at=NOW)
    result = forward.score(receipt, saved["sha256"], outcomes, simulated_at=AFTER)
    assert [s["extra_cents"] for s in result["scenarios"]] == [0, 1]
    for key, rule, feed in [("A", a, forecasts), ("B", b, other)]:
        expected = evaluate(books, feed, outcomes, rule=rule).summary
        assert result["scenarios"][0][key]["net_cents"] == expected["net_cents"]
        assert saved["entries"][key]["forecast_cost_cents"] == expected["forecast_cost_cents"]


def test_clock_rechecked_after_trusted_callback(receipt, monkeypatch):
    books, _, _ = window()
    times = iter([NOW, CLOSE])
    monkeypatch.setattr(forward, "_clock", lambda _: next(times))
    with pytest.raises(ValueError, match="closed"):
        forward.freeze(receipt, books, rule=Strategy(lambda _: None))
    assert not receipt.exists()


def test_real_clock_record_cannot_be_relabelled_or_fast_forwarded(receipt, monkeypatch):
    books, _, outcomes = window()
    with monkeypatch.context() as m:
        m.setattr(forward, "_clock", lambda _: NOW)
        saved = forward.freeze(receipt, books, rule=RULE)
    assert saved["source"] == "local"
    with pytest.raises(ValueError, match="simulated clock"):
        forward.score(receipt, saved["sha256"], outcomes, simulated_at=AFTER)


def test_changed_receipt_cannot_be_followed_through_a_link(receipt, tmp_path):
    books, _, outcomes = window()
    digest = forward.freeze(receipt, books, rule=RULE, simulated_at=NOW)["sha256"]
    link = tmp_path / "link"
    link.symlink_to(receipt)
    with pytest.raises(ValueError):
        forward.score(link, digest, outcomes, simulated_at=AFTER)
    with pytest.raises(ValueError):
        forward.freeze(link, books, rule=RULE, simulated_at=NOW)


def test_fictional_walkthrough(capsys):
    from importlib import import_module

    import_module("examples.09_forward_check").main()
    out = capsys.readouterr().out
    assert "1 missing outcome" in out
    assert "0¢ 171 15 156 -2" in " ".join(out.split())


def test_unused_model_billing_cannot_be_silently_ignored(receipt):
    books, forecasts, _ = window()
    with pytest.raises(ValueError, match="forecast"):
        forward.freeze(receipt, books, forecasts, rule=RULE, simulated_at=NOW)
    assert not receipt.exists()
