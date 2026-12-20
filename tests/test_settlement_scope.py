"""One primary settlement history. These examples never access an account."""
import json

import pytest

from kalshi_toolbox.agent.learnings import reconcile_outcomes
from kalshi_toolbox.agent.policy import build_settled_records
from kalshi_toolbox.agent.settle import (
    fetch_settlements,
    load_settlements,
    record_settlements,
    settlement_pnl,
    settlement_to_record,
    summarize_settlements,
    unseen_settlements,
)
from kalshi_toolbox.utils.records import RecordError


def raw(**extra):
    return dict(
        dict(
            ticker="EXAMPLE",
            yes_count_fp="2.00",
            no_count_fp="0",
            yes_total_cost_dollars="1.00",
            no_total_cost_dollars="0",
            market_result="yes",
            fee_cost="0.01",
            revenue_dollars="2.00",
            settled_time="2030-01-02T00:00:00Z",
        ),
        **extra,
    )


class Pages:
    def __init__(self, *pages):
        self.left = iter(pages)
        self.reads = []

    async def _make_authenticated_request(self, method, path, params):
        assert method == "GET" and path == "/trade-api/v2/portfolio/settlements"
        self.reads.append(params.copy())
        return next(self.left)


async def test_every_page_pins_the_primary_and_overlap_is_not_part_of_coverage():
    client = Pages(
        {"settlements": [raw(), raw()], "cursor": "next"},
        {"settlements": [raw(ticker="B")], "cursor": ""},
    )
    assert await fetch_settlements(client, 2) == [raw(), raw(ticker="B")]
    assert [p.get("subaccount") for p in client.reads] == [0, 0]
    assert client.reads[1]["cursor"] == "next"


@pytest.mark.parametrize(
    "scope",
    [
        {"subaccount": 1},
        {"subaccount_number": 2},
        {"exchange_index": 4},
        {"subaccount": False},
        {"exchange_index": "0"},
        {"subaccount": 0, "subaccount_number": 3},
    ],
)
async def test_wrong_partition_never_enters_account_output_journal_or_local_append(scope, tmp_path):
    path = tmp_path / "local"
    client = Pages(
        {"settlements": [raw()], "cursor": "next"},
        {"settlements": [raw(ticker="OTHER", **scope)], "cursor": ""},
    )
    with pytest.raises(RecordError):
        await fetch_settlements(client, 2)
    with pytest.raises(RecordError):
        settlement_pnl(raw(**scope))
    local = dict(settlement_pnl(raw()), **scope)
    for f in (
        lambda: record_settlements([local], str(path)),
        lambda: summarize_settlements([local]),
        lambda: reconcile_outcomes([], [local]),
        lambda: settlement_to_record(local),
        lambda: build_settled_records([], [local]),
    ):
        with pytest.raises(RecordError):
            f()
        assert not path.exists()
    path.write_text(json.dumps(local) + "\n")
    with pytest.raises(RecordError):
        load_settlements(str(path), strict=True)


@pytest.mark.parametrize(
    "page",
    [
        {"settlements": [raw()]},
        {"settlements": [raw()], "cursor": None},
        {"settlements": [raw()], "cursor": False},
        {"settlements": [raw()], "cursor": " "},
        {"settlements": [raw()], "cursor": "next\npage"},
        {"settlements": [raw()], "cursor": " next"},
        {"settlements": [raw()], "cursor": "", "error": "unverified"},
        {"settlements": [raw()], "cursor": "", "exchange_index": 2},
        {"settlements": [raw()], "cursor": "", "subaccount": 1},
        {"settlements": [raw()], "cursor": "", "subaccount_number": False},
        {"settlements": [raw(), None], "cursor": ""},
        {"settlements": [raw(), raw(market_result="no")], "cursor": ""},
        {"settlements": [raw(), raw(ticker="")], "cursor": ""},
    ],
)
async def test_even_last_requested_page_must_be_readable(page):
    with pytest.raises(RecordError):
        await fetch_settlements(Pages(page), limit=1)


@pytest.mark.parametrize("n", [True, 0, -1, 1.0])
async def test_bad_limit_cannot_start_read(n):
    client = Pages({"settlements": [], "cursor": ""})
    with pytest.raises(RecordError):
        await fetch_settlements(client, n)
    assert not client.reads


async def test_repeated_cursor_on_page_reaching_limit_still_fails():
    with pytest.raises(RecordError):
        await fetch_settlements(
            Pages(
                {"settlements": [raw()], "cursor": "next"},
                {"settlements": [raw(ticker="B")], "cursor": "next"},
            ),
            2,
        )


@pytest.mark.parametrize(
    "changed", [{"settled_time": "2030-01-02T00:00:01Z"}, {"count": True}, {"won": 1}]
)
def test_a_corrected_record_never_looks_like_a_second_win_or_an_identical_repeat(changed, tmp_path):
    row = settlement_pnl(raw())
    path = tmp_path / "log"
    record_settlements([row], str(path))
    before = path.read_bytes()
    other = dict(row, **changed)
    with pytest.raises(RecordError, match="Changed"):
        unseen_settlements([row], [other])
    with pytest.raises(RecordError):
        record_settlements([other], str(path))
    assert before == path.read_bytes()


def test_mixed_sides_keep_dollars_but_cannot_supply_a_directional_win_or_policy_label():
    combined = settlement_pnl(raw(no_count_fp="1", no_total_cost_dollars="0.2000"))
    summary = summarize_settlements([combined])
    assert summary["n"] == 1 and summary["pnl"] == 0.79
    assert summary["binary_n"] == 0 and summary["win_rate"] is None
    assert list(summary["by_side"]) == ["mixed"]
    assert settlement_to_record(combined) is None
    assert build_settled_records([], [combined]) == []


def test_fractional_fees_do_not_round_per_trade():
    rows = [settlement_pnl(raw(ticker=f"CASE-{n}", fee_cost="0.999999")) for n in range(150)]
    result = summarize_settlements(rows)
    assert result["pnl"] == result["by_side"]["yes"]["pnl"] == 0.00015
