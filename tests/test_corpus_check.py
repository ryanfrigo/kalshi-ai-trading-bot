"""Developer preflight for saved snapshots. No strategy, outcomes or account access."""

import gzip
import json
from datetime import timedelta

import pytest

from kalshi_toolbox.cli import build_parser
from kalshi_toolbox.data import corpus
from kalshi_toolbox.sim.commands import prefilter
from tests.test_sim import T0, row, write_day


def complete(ticker="PRIVATE-MARKET", day=0, **changes):
    r = row(
        ticker,
        day=day,
        cat="PRIVATE-CATEGORY",
        event_ticker="PRIVATE-EVENT",
        yes_bid_size_fp="3.50",
        yes_ask_size_fp="2.00",
    )
    r["capture_started_at"] = (T0 + timedelta(days=day, seconds=-5)).isoformat()
    return {**r, **changes}


def check(capsys, *args, code=0):
    parsed = build_parser().parse_args(["corpus-check", "--json", *map(str, args)])
    with pytest.raises(SystemExit) as done:
        parsed.func(parsed)
    assert done.value.code == code
    captured = capsys.readouterr()
    assert not captured.err and "PRIVATE" not in captured.out
    return json.loads(captured.out)


def test_clean_directory_is_read_only_and_does_not_touch_a_strategy_or_outcomes(tmp_path, capsys):
    path = write_day(tmp_path, 0, [complete()])
    (tmp_path / "outcomes.jsonl").write_text("must not parse")
    (tmp_path / "strategy.py").write_text("raise RuntimeError('PRIVATE')")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    result = check(capsys, "--corpus", tmp_path)
    assert result["status"] == "ok" and result["source"] == "local"
    assert result["issues"] == [] and result["warnings"] == []
    assert result["valid_days"] == result["markets"] == 1
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert path.name not in json.dumps(result)


def test_demo_explains_broken_quiet_and_corrected_feeds_without_reading_private_files(
    monkeypatch, capsys
):
    def forbidden(*a, **kw):
        pytest.fail("A demo touched disk")

    monkeypatch.setattr(corpus, "read_day", forbidden)
    result = check(capsys, "--demo")
    assert result["source"] == "synthetic" and result["status"] == "ok"
    assert result["examples"] == ["price_schema", "unquoted", "ok"]
    for option in (("--corpus", "PRIVATE"), ("--start", "20260101"), ("--end", "20260102")):
        result = check(capsys, "--demo", *option, code=2)
        assert result["issues"] == ["demo_only"]


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({"yes_bid": None}, "price_schema"),
        ({"yes_bid": True}, "price_schema"),
        ({"no_ask": 62}, "price_schema"),
        ({"yes_bid": 0.45}, "conflicting_quotes"),
        ({"yes_ask": 0.409}, "conflicting_quotes"),
        ({"vol": -1}, "volume_schema"),
        ({"oi": False}, "volume_schema"),
        ({"yes_bid_size_fp": "1.000"}, "size_schema"),
        ({"close": "not a date"}, "timestamp"),
        ({"ts": "2030-01-01T15:00:00"}, "timestamp"),
        ({"capture_started_at": (T0 + timedelta(seconds=1)).isoformat()}, "timestamp"),
        ({"capture_started_at": (T0 - timedelta(days=1)).isoformat()}, "timestamp"),
        ({"ticker": " "}, "identity"),
        ({"result": "yes"}, "outcomes_in_input"),
        ({"settlement_ts": "2030-04-01T12:00:00Z"}, "outcomes_in_input"),
        ({"settlement_value": 100}, "outcomes_in_input"),
        ({"yes_settlement_value_dollars": "1.0000"}, "outcomes_in_input"),
        ({"yes_ask": 1, "no_ask": 1, "yes_bid": 0, "no_bid": 0}, "unquoted"),
    ],
)
def test_drift_is_refused_by_both_cli_and_prefilter(tmp_path, changes, expected, capsys):
    path = write_day(tmp_path, 0, [complete(**changes)])
    result = check(capsys, "--corpus", tmp_path, code=1)
    assert expected in result["issues"] and result["valid_days"] == 0
    assert prefilter([path], lambda _: pytest.fail("bad day reached the strategy")) == []


@pytest.mark.parametrize(
    "bad",
    [
        "not-json",
        "[]",
        '{"ticker":"first","ticker":"second"}',
        '{"price":NaN}',
        '{"price":1e999}',
        "null",
    ],
)
def test_unreadable_input_never_leaks_source_text_or_yields_a_clean_report(tmp_path, capsys, bad):
    path = write_day(tmp_path, 0, [complete()])
    with gzip.open(path, "at") as f:
        f.write(bad + "\n")
    report = check(capsys, "--corpus", tmp_path, code=1)
    assert "unreadable" in report["issues"] and report["markets"] == 0


def test_ambiguous_day_name_broken_gzip_and_symlink_are_not_days(tmp_path, capsys):
    path = write_day(tmp_path, 0, [complete()])
    path.rename(tmp_path / "markets_20300101-PRIVATE.jsonl.gz")
    (tmp_path / "markets_20300102.jsonl.gz").write_bytes(b"bad")
    (tmp_path / "markets_20300103.jsonl.gz").symlink_to(tmp_path / "missing")
    report = check(capsys, "--corpus", tmp_path, code=1)
    assert "filename" in report["issues"] and "unreadable" in report["issues"]
    assert not report["valid_days"]


def test_duplicates_and_changed_labels_cannot_multiply_evidence(tmp_path, capsys):
    first = write_day(tmp_path, 0, [complete(), complete()])
    assert check(capsys, "--corpus", tmp_path)["markets"] == 1
    second = write_day(tmp_path, 1, [complete(day=1, event_ticker="DIFFERENT")])
    conflict = write_day(tmp_path, 2, [complete(day=2), complete(day=2, oi=1)])
    result = check(capsys, "--corpus", tmp_path, code=1)
    assert "duplicate_market" in result["issues"] and "identity" in result["issues"]
    assert result["markets"] == result["valid_days"] == 1
    seen = []
    prefilter([first, second, conflict], lambda m: seen.append(m["ticker"]))
    assert seen == ["PRIVATE-MARKET"]


def test_old_price_only_files_stay_readable_with_explicit_caveats(tmp_path, capsys):
    write_day(tmp_path, 0, [row()])
    report = check(capsys, "--corpus", tmp_path)
    assert set(report["warnings"]) == {"legacy_time", "missing_depth", "missing_events"}
    report = check(capsys, "--corpus", tmp_path, "--require-depth", code=1)
    assert "missing_depth" in report["issues"]
    assert report["valid_days"] == 1


def test_coverage_window_and_sudden_contraction(tmp_path, capsys):
    write_day(tmp_path, 0, [complete(str(i)) for i in range(4)])
    write_day(tmp_path, 1, [complete(day=1)])
    write_day(tmp_path, 3, [complete(day=3)])
    report = check(capsys, "--corpus", tmp_path, "--start", "20300101", "--end", "20300105", code=1)
    assert report["valid_days"] == 3 and report["missing_days"] == 2
    assert report["issues"] == ["missing_days"] and "market_drop" in report["warnings"]
    one = check(capsys, "--corpus", tmp_path, "--start", "20300103", "--end", "20300103", code=1)
    assert one["missing_days"] == 1 and "no_files" in one["issues"]


@pytest.mark.parametrize("start,end", [("bad", ""), ("20300229", ""), ("20301201", "20300401")])
def test_invalid_boundaries_are_reported_without_opening_an_input(capsys, start, end):
    report = check(capsys, "--corpus", "PRIVATE", "--start", start, "--end", end, code=2)
    assert report["issues"] == ["window"]
