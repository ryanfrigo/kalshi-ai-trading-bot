"""Saved results must follow evidence and withstand later journal updates."""

import json

import pytest

from kalshi_toolbox.agent.journal import load_journal, write_journal
from kalshi_toolbox.utils.records import RecordError
from tests.test_request_transitions import _create, _state


def _outcome(**changes):
    return dict(
        dict(won=True, pnl=0.625, pnl_source="position_match", settled_time=None), **changes
    )


@pytest.mark.parametrize(
    "kind,state",
    [
        ("buy", "pending"),
        ("buy", "ack"),
        ("buy", "0.00"),
        ("buy", "rejected"),
        ("sell", "1.25"),
        ("sell", "5.00"),
    ],
)
def test_only_a_filled_purchase_can_gain_a_forecast_result(tmp_path, kind, state):
    original = _state(kind, state)
    file = _create(tmp_path, original)
    before = file.read_bytes()
    with pytest.raises(RecordError):
        write_journal([dict(original, outcome=_outcome())], str(file))
    assert file.read_bytes() == before


@pytest.mark.parametrize(
    "value",
    [
        False,
        [],
        {},
        {"won": True},
        _outcome(won=1),
        _outcome(pnl=True),
        _outcome(pnl="0.625"),
        _outcome(pnl_source="guess"),
        _outcome(settled_time=1),
        _outcome(settled_time=""),
        _outcome(settled_time="tomorrow"),
        _outcome(settled_time="2033-01-06T01:00:00"),
        _outcome(settled_time="2033-01-06T01:00:00.1234567Z"),
        _outcome(settled_time="2033-01-06T01:00:00+00:75"),
        _outcome(settled_time="2033-01-06X01:00:00Z"),
        _outcome(settled_time="0001-01-01T00:00:00+04:00"),
    ],
)
def test_invalid_result_is_refused_at_write_and_cannot_be_read_as_valid(tmp_path, value):
    rec = _state("buy", "1.25")
    file = _create(tmp_path, rec)
    changed = dict(rec, outcome=value)
    before = file.read_bytes()
    with pytest.raises(RecordError):
        write_journal([changed], str(file), expected=[rec])
    assert before == file.read_bytes()
    file.write_text(json.dumps(changed) + "\n")
    with pytest.raises(RecordError):
        load_journal(str(file), strict=True)


@pytest.mark.parametrize(
    "change",
    [
        None,
        _outcome(won=False),
        _outcome(pnl=0),
        _outcome(pnl_source="allocated_settlement"),
        _outcome(extra=1),
    ],
)
def test_existing_result_cannot_be_rewritten_or_dropped(tmp_path, change):
    original = dict(_state("buy", "1.25"), outcome=_outcome())
    file = _create(tmp_path, original)
    with pytest.raises(RecordError):
        write_journal([dict(original, outcome=change)], str(file))
    assert load_journal(str(file), strict=True) == [original]


@pytest.mark.parametrize("source", ["position_match", "allocated_settlement"])
def test_only_missing_resolution_time_can_be_enriched(tmp_path, source):
    original = _state("buy", "1.25")
    file = _create(tmp_path, original)
    settled = dict(original, outcome=_outcome(pnl_source=source))
    write_journal([settled], str(file), expected=[original])
    resolved = dict(settled, outcome=dict(settled["outcome"], settled_time="2033-01-06T01:00:00Z"))
    write_journal([resolved], str(file), expected=[settled])
    assert load_journal(str(file), strict=True) == [resolved]
    for instant in [None, "2033-01-07T02:00:00Z"]:
        with pytest.raises(RecordError):
            write_journal(
                [dict(resolved, outcome=dict(resolved["outcome"], settled_time=instant))], str(file)
            )
    assert load_journal(str(file), strict=True) == [resolved]


@pytest.mark.parametrize("result,revenue,pnl", [("no", "1.25", 0.615), ("yes", "0.00", -0.635)])
def test_records_from_the_settlement_reader_round_trip(tmp_path, result, revenue, pnl):
    from kalshi_toolbox.agent.learnings import reconcile_outcomes
    from kalshi_toolbox.agent.outcome_review import disputed_outcomes
    from kalshi_toolbox.agent.settle import settlement_pnl

    receipt = _state("buy", "1.25")
    file = _create(tmp_path, receipt)
    first = settlement_pnl(
        dict(
            ticker=receipt["ticker"],
            market_result=result,
            no_count_fp="1.25",
            yes_count_fp="0.00",
            no_total_cost_dollars="0.6250",
            yes_total_cost_dollars="0.00",
            fee_cost="0.0100",
            revenue_dollars=revenue,
        )
    )
    rows, count = reconcile_outcomes([receipt], [first])
    assert count == 1 and rows[0]["outcome"] == _outcome(won=result == "no", pnl=pnl)
    write_journal(rows, str(file), expected=[receipt])
    richer = dict(first, settled_time="2033-01-06T01:00:00Z")
    enriched, count = reconcile_outcomes(load_journal(str(file), strict=True), [richer])
    assert count == 0 and enriched[0]["outcome"]["settled_time"] == richer["settled_time"]
    write_journal(enriched, str(file), expected=rows)
    current = load_journal(str(file), strict=True)
    assert not disputed_outcomes(current, [richer])
    assert reconcile_outcomes(current, [richer]) == (current, 0)
