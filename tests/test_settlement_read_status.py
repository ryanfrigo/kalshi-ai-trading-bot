"""Settlement checks must respect failures even if the dollars balance."""

import json
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.agent import settle, settlement_check
from kalshi_toolbox.agent.learnings import _index_settlements
from kalshi_toolbox.utils.records import RecordError

RAW = {
    "ticker": "DEMO",
    "market_result": "yes",
    "yes_count_fp": "2.00",
    "no_count_fp": "0.00",
    "yes_total_cost_dollars": "0.80",
    "no_total_cost_dollars": "0.00",
    "fee_cost": "0.04",
    "revenue": 200,
}
GOOD = {"status_code": 200, "empty_body": False, "success": True, "market_ticker": "DEMO"}
BAD = [
    ({"status_code": 206}, "reply"),
    ({"status_code": 500}, "reply"),
    ({"status_code": 200.0}, "reply"),
    ({"status_code": None}, "reply"),
    ({"empty_body": True}, "reply"),
    ({"empty_body": 0}, "reply"),
    ({"success": False}, "reply"),
    ({"success": 1}, "reply"),
    ({"error": None}, "reply"),
    ({"error": "internal message"}, "reply"),
    ({"market_ticker": "OTHER"}, "market"),
    ({"market_ticker": None}, "market"),
]


@pytest.mark.parametrize("change,code", BAD)
async def test_discard_the_page_even_if_the_problem_is_beyond_the_limit(change, code):
    raw = RAW | change
    client = AsyncMock()
    client._make_authenticated_request.return_value = {
        "cursor": "",
        "settlements": [dict(RAW, ticker="FIRST"), raw],
    }
    with pytest.raises(RecordError) as error:
        await settle.fetch_settlements(client, limit=1)
    assert "internal message" not in str(error.value)
    with pytest.raises(RecordError):
        settle.settlement_pnl(raw)


@pytest.mark.parametrize("change,code", BAD)
def test_no_credit_or_learning_from_unverified_records(tmp_path, change, code):
    row = settle.settlement_pnl(RAW) | change
    target = tmp_path / "sample.jsonl"
    with pytest.raises(RecordError):
        settle.record_settlements([row], str(target))
    assert not target.exists()
    with pytest.raises(RecordError):
        settle.summarize_settlements([row])
    with pytest.raises(RecordError):
        settle.settlement_to_record(row)
    with pytest.raises(RecordError):
        _index_settlements([row])
    contents = "\n" + json.dumps(row) + "\n"
    target.write_text(contents)
    with pytest.raises(RecordError):
        settle.load_settlements(str(target), strict=True)
    result = settlement_check.check_file(str(target))
    assert result["review_required"] and not result["coverage_verified"]
    assert result["issues"] == [{"line": 2, "code": code}]
    assert "DEMO" not in str(result) and "internal message" not in str(result)
    assert target.read_text() == contents


@pytest.mark.parametrize("metadata", [{}, GOOD])
async def test_matching_optional_metadata_does_not_change_the_receipt(tmp_path, metadata):
    raw = RAW | metadata
    client = AsyncMock()
    client._make_authenticated_request.return_value = {"settlements": [raw], "cursor": ""}
    assert await settle.fetch_settlements(client) == [raw]
    row = settle.settlement_pnl(raw)
    assert row == settle.settlement_pnl(RAW)
    path = str(tmp_path / "verified.jsonl")
    entry = row | metadata
    assert settle.record_settlements([entry], path) == [entry]
    assert settle.load_settlements(path, strict=True) == [entry]
    assert not settlement_check.check_file(path)["review_required"]
    assert settle.summarize_settlements([entry])["pnl"] == 1.16
