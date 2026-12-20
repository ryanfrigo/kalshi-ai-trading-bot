"""Do not count an exchange payment twice. All input records are invented."""

from copy import deepcopy
import json

import pytest

from kalshi_toolbox.agent import settle, settlement_check
from kalshi_toolbox.utils.records import RecordError
from tests.test_shared_settlements import RAW, SETTLED


def test_arithmetic_with_no_market_labels_stays_available_for_fictional_examples():
    row = {k: v for k, v in SETTLED.items() if k != "ticker"}
    assert settle.summarize_settlements([row, row])["n"] == 2


def test_two_copies_of_one_named_result_contribute_cash_and_count_once():
    single = settle.summarize_settlements([SETTLED])
    copies = [SETTLED, dict(reversed(list(SETTLED.items())))]
    assert settle.summarize_settlements(copies) == single


@pytest.mark.parametrize("other", ["fictitious", "Fictitious", None, ""])
@pytest.mark.parametrize("reverse", [False, True])
def test_a_named_statement_cannot_hide_a_repeat_in_an_alias_or_missing_label(other, reverse):
    batch = [SETTLED, dict(SETTLED, ticker=other)]
    if reverse:
        batch.reverse()
    before = deepcopy(batch)
    with pytest.raises(RecordError):
        settle.summarize_settlements(batch)
    assert batch == before


def test_a_case_variant_in_a_later_batch_blocks_the_whole_append(tmp_path):
    path = tmp_path / "copy.jsonl"
    settle.record_settlements([SETTLED], str(path))
    before = path.read_bytes()
    with pytest.raises(RecordError, match="Changed settlement"):
        settle.record_settlements(
            [dict(SETTLED, ticker="ANOTHER"), dict(SETTLED, ticker="Fictitious")], str(path)
        )
    assert path.read_bytes() == before


def test_diagnostic_points_to_both_lines_and_preserves_the_input(tmp_path):
    path = tmp_path / "copy.jsonl"
    content = json.dumps(SETTLED) + "\n\n" + json.dumps(dict(SETTLED, ticker="fictitious"))
    path.write_text(content)
    report = settlement_check.check_file(str(path))
    assert report["review_required"]
    assert report["issues"] == [{"line": 3, "code": "conflict", "earlier_line": 1}]
    assert "fictitious" not in str(report).lower()
    with pytest.raises(RecordError):
        settle.load_settlements(str(path), strict=True)
    assert path.read_text() == content


@pytest.mark.parametrize("limit", [2, 10])
async def test_case_variant_in_the_final_page_blocks_even_if_past_the_requested_count(limit):
    class Client:
        async def _make_authenticated_request(self, method, path, params):
            assert method == "GET"
            if not params.get("cursor"):
                return {"settlements": [RAW], "cursor": "more"}
            return {
                "settlements": [dict(RAW, ticker="MORE"), dict(RAW, ticker="Fictitious")],
                "cursor": "",
            }

    with pytest.raises(RecordError, match="Changed settlement"):
        await settle.fetch_settlements(Client(), limit=limit)


def test_distinct_labels_still_contribute_to_cash():
    report = settle.summarize_settlements([SETTLED, dict(SETTLED, ticker="FICTITIOUS-2")])
    assert report["n"] == report["wins"] == 2
    assert report["pnl"] == 3.7
