"""A changed or incomplete settlement must not reappear via an account-only fallback."""
import json
from decimal import Decimal

import pytest

from kalshi_toolbox.agent.policy import build_settled_records
from kalshi_toolbox.agent.settle import (
    load_settlements,
    record_settlements,
    settlement_pnl,
    settlement_to_record,
    summarize_settlements,
)
from kalshi_toolbox.utils.records import RecordError
from tests.test_shared_settlements import BUY, RAW, SETTLED


@pytest.mark.parametrize(
    "change",
    [
        {"cost": True},
        {"pnl": "1e50"},
        {"fee": -0.01, "pnl": 1.885},
        {"revenue": 250, "pnl": 249.35},
        {"revenue": 250},
        {"pnl": 1.850001},
        {"won": 1},
        {"won": False},
        {"mixed_sides": 0},
        {"count": "2.51"},
        {"fee": "0.0250001"},
        {"result": "no"},
        {"count": "0"},
    ],
)
def test_bad_binary_evidence_cannot_reenter_policy_or_a_private_report(change, tmp_path):
    row = dict(SETTLED, **change)
    for attempt in (
        lambda: settlement_to_record(row),
        lambda: summarize_settlements([row]),
        lambda: build_settled_records([BUY], [row]),
    ):
        with pytest.raises(RecordError) as error:
            attempt()
        assert row["ticker"] not in str(error.value)
    path = tmp_path / "saved"
    path.write_text(json.dumps(row) + "\n")
    before = path.read_bytes()
    with pytest.raises(RecordError):
        load_settlements(str(path), strict=True)
    assert load_settlements(str(path)) == [row]
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "change",
    [
        {"fee": None},
        {"pnl": None},
        {"count": False},
        {"revenue": "2.500001"},
        {"held_side": "unknown"},
        {"mixed_sides": True, "pnl": 200},
        {"result": "scalar", "pnl": 200},
    ],
)
def test_one_unverified_amount_protects_the_entire_batch_and_earlier_records(change, tmp_path):
    path = tmp_path / "saved"
    record_settlements([SETTLED], str(path))
    before = path.read_bytes()
    batch = [dict(SETTLED, ticker="NEW"), dict(SETTLED, ticker="CHANGED", **change)]
    with pytest.raises(RecordError):
        record_settlements(batch, str(path))
    assert path.read_bytes() == before
    assert load_settlements(str(path), strict=True) == [SETTLED]


@pytest.mark.parametrize(
    "change",
    [
        {"yes_count_fp": "0"},
        {"yes_count_fp": "0", "revenue_dollars": "0"},
        {"market_result": "no"},
        {"revenue_dollars": "2.49"},
        {"yes_count_fp": "10000000000000000.01", "revenue_dollars": "10000000000000000.01"},
        {"yes_count_fp": "99999999999999999", "revenue_dollars": "99999999999999999"},
    ],
)
def test_raw_rows_must_survive_conversion_and_match_a_supported_payout(change):
    with pytest.raises(RecordError):
        settlement_pnl(dict(RAW, **change))


def test_mixed_and_scalar_rows_keep_net_cash_without_a_prediction(tmp_path):
    mixed = settlement_pnl(dict(RAW, no_count_fp="0.20", no_total_cost_dollars="0.10"))
    scalar = settlement_pnl(
        dict(RAW, ticker="SCALAR", market_result="scalar", revenue_dollars="1.251")
    )
    path = str(tmp_path / "settled")
    assert record_settlements([mixed, scalar], path) == [mixed, scalar]
    history = load_settlements(path, strict=True)
    assert build_settled_records([], history) == []
    summary = summarize_settlements(history)
    assert summary["binary_n"] == 0
    assert Decimal(str(summary["pnl"])) == Decimal("2.351")


def test_cent_revenue_may_be_zero_but_a_cashless_empty_position_has_no_result():
    empty = dict(
        RAW, yes_count_fp="0", yes_total_cost_dollars="0", fee_cost="0", revenue_dollars="0"
    )
    assert settlement_pnl(empty) is None
