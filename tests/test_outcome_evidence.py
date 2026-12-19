"""Fictional receipts. A damaged outcome must never turn into a winning trade."""

import json

import pytest

from kalshi_toolbox.data.outcomes import load_outcomes, parse_outcome, save_outcomes

STAMP = "2030-03-10T00:00:00Z"
WIRE = {
    "ticker": "DEMO",
    "status": "finalized",
    "result": "yes",
    "settlement_ts": STAMP,
    "settlement_value_dollars": "1.00",
    "notional_value_dollars": "1.0000",
}
CACHED = {"yes_value": 1.0, "settled_ts": STAMP, "result": "yes"}


@pytest.mark.parametrize(
    "bad",
    [
        {"market_ticker": "DIFFERENT"},
        {"notional_value_dollars": "0.50"},
        {"ticker": ""},
        {"yes_value": False},
        {"yes_value": 0},
        {"yes_settlement_value_dollars": "0.5"},
        {"notional_value": 50},
        {"settlement_value": 0},
        {"settlement_value": True},
        {"result": "void"},
        {"result": "unknown"},
        {"result": False},
        {"result": []},
        {"settlement_value_dollars": "1.00000000000000001"},
        {"settlement_value_dollars": 1},
        {"settlement_value_dollars": "1e0"},
        {"settlement_value_dollars": " 1"},
        {"settlement_value_dollars": "+1.0"},
        {"result": "scalar", "settlement_value_dollars": "0.7654321"},
        {"result": "scalar", "settlement_value_dollars": "0.355", "settlement_value": 36},
        {"result": "void", "settlement_value_dollars": "0"},
        {"result": "no", "settlement_value_dollars": "1e-999"},
    ],
)
def test_settlement_requires_known_dollar_payout_and_consistent_aliases(bad):
    assert parse_outcome({**WIRE, **bad}) is None


@pytest.mark.parametrize("label", ["", "scalar"])
@pytest.mark.parametrize("status", ["finalized", "settled"])
def test_fractional_outcomes_retain_six_decimals_on_disk(tmp_path, label, status):
    record = parse_outcome(
        {**WIRE, "status": status, "result": label, "settlement_value_dollars": "0.000001"}
    )
    assert record == {"yes_value": 1e-6, "result": label, "settled_ts": STAMP}
    dest = tmp_path / "outcomes.jsonl"
    save_outcomes(dest, {"DEMO": record})
    assert load_outcomes(dest) == {"DEMO": record}


@pytest.mark.parametrize(
    "raw",
    [
        '"yes_value":1,"yes_value":0',
        '"yes_value":0,"result":"no","result":"yes"',
        '"yes_value":1,"extra":{"value":true,"value":false}',
        '"yes_value":1,"result":"unknown"',
        '"yes_value":0,"result":"void"',
        '"yes_value":1.00000000000000001,"result":"yes"',
        '"yes_value":0.0000001',
        '"yes_value":1,"extra":NaN',
        '"yes_value":"   1"',
        '"yes_value":1,"ticker":"OTHER"',
        '"yes_value":1,"market_ticker":"OTHER"',
        '"yes_value":1,"settlement_value_dollars":"0"',
        '"yes_value":1,"yes_settlement_value_dollars":"0"',
        '"yes_value":1,"settlement_value":0',
        '"yes_value":1,"notional_value_dollars":"2"',
        '"yes_value":1,"status":"active"',
        '"yes_value":1,"settlement_ts":"2030-02-01T00:00:00Z"',
    ],
)
def test_malformed_line_is_counted_and_prevents_future_append(tmp_path, raw):
    dest = tmp_path / "outcomes.jsonl"
    original = (
        json.dumps({"ticker": "OTHER", **CACHED})
        + "\n"
        + '{"ticker":"DEMO","settled_ts":"'
        + STAMP
        + '",'
        + raw
        + "}\n"
    )
    dest.write_text(original)
    invalid = []
    assert load_outcomes(dest, invalid=invalid) == {"OTHER": CACHED}
    assert invalid == [2]
    with pytest.raises(ValueError):
        save_outcomes(dest, {"NEW": CACHED})
    assert dest.read_text() == original


@pytest.mark.parametrize(
    "override",
    [
        {"ticker": "OTHER"},
        {"result": "void"},
        {"result": False},
        {"result": "unknown"},
        {"yes_value": 0.3333333, "result": "scalar"},
        {"yes_value": True},
        {"yes_value": float("nan")},
        {"yes_value": "1"},
        {"settlement_value_dollars": "0.0"},
        {"settlement_value": 0},
        {"yes_settlement_value_dollars": "0"},
        {"status": "disputed"},
        {"market_ticker": "OTHER"},
        {"notional_value": 200},
    ],
)
def test_bad_record_blocks_whole_batch_before_any_write(tmp_path, override):
    dest = tmp_path / "outcomes.jsonl"
    with pytest.raises(ValueError):
        save_outcomes(dest, {"A": CACHED, "DEMO": {**CACHED, **override}})
    assert not dest.exists()


def test_optional_corroborating_fields_canonicalized_on_save(tmp_path):
    dest = tmp_path / "outcomes.jsonl"
    save_outcomes(
        dest,
        {
            "DEMO": {
                **CACHED,
                **WIRE,
                "settlement_value": 100,
                "market_ticker": "DEMO",
                "settlement_ts": "2030-03-10T01:00:00+01:00",
            }
        },
    )
    assert load_outcomes(dest) == {"DEMO": CACHED}
    assert json.loads(dest.read_text()) == {"ticker": "DEMO", **CACHED}
