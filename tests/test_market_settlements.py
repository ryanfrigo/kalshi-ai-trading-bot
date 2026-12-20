"""Synthetic market evidence must agree before it can change a paper result."""

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.data.outcomes import checked_outcome, fetch_outcomes, parse_outcome
from kalshi_toolbox.paper import runner, tracker
from kalshi_toolbox.paper.signals import ScanError
from kalshi_toolbox.utils.settlement import Settlement, final_settlement
from tests.test_outcome_lookup import Pages, page

OPEN = datetime(2020, 2, 1, tzinfo=timezone.utc)
DONE = "2020-02-02T20:30:00.123456Z"
MARKET = {"ticker": "DEMO", "status": "finalized", "result": "yes", "settlement_ts": DONE}
CACHED = {"yes_value": 1.0, "result": "yes", "settled_ts": DONE}
BAD_CLOCKS = [
    "2020-02-02X20:30:00.123456Z",
    "2020-02-02T20:30Z",
    "2020-02-02T20:30:00.1234567Z",
    "2020-02-02T20:30:00.123456+00:00:15",
    "2020-02-02T20:30:00.123456+00:90",
    "2020-02-02T20:30:00.123456",
    "2020-02-02T20:30:00.123456-25:00",
]


@pytest.mark.parametrize(
    "change",
    [
        {"settled_ts": "2020-02-02T20:30:01.123456Z"},
        {"settled_ts": None},
        {"yes_settlement_value_dollars": "0.0000"},
        {"yes_settlement_value_dollars": 1},
        {"yes_value": False},
        {"yes_value": True},
        {"yes_value": 0},
        {"yes_value": "1.0"},
        {"yes_value": float("inf")},
        {"yes_value": None},
        {"error": None},
        {"success": 1},
        {"empty_body": True},
        {"status_code": 206},
        *[{"settlement_ts": stamp} for stamp in BAD_CLOCKS],
    ],
)
def test_one_conflict_blocks_both_outcomes(change):
    row = MARKET | change
    assert final_settlement(row, "DEMO", OPEN) is None
    assert parse_outcome(row) is None


@pytest.mark.parametrize(
    "change",
    [
        {"success": False},
        {"status_code": 206},
        {"error": "demo"},
        *[{"settled_ts": stamp} for stamp in BAD_CLOCKS],
    ],
)
def test_a_local_copy_cannot_erase_a_damaged_receipt(change):
    with pytest.raises(ValueError):
        checked_outcome("DEMO", CACHED | change)


@pytest.mark.parametrize("label, amount", [("yes", "1"), ("no", "0"), ("scalar", "0.121314")])
def test_equivalent_clocks_and_consistent_prices_are_good_evidence(label, amount):
    row = MARKET | dict(
        result=label,
        settlement_value_dollars=amount,
        yes_settlement_value_dollars=amount,
        yes_value=float(amount),
        settled_ts="2020-02-02T15:30:00.123456-05:00",
    )
    assert final_settlement(row, "DEMO", OPEN) == Settlement(
        datetime.fromisoformat(DONE), Decimal(amount)
    )
    assert parse_outcome(row) == checked_outcome("DEMO", CACHED | row | {"settled_ts": DONE})


@pytest.mark.parametrize(
    "field,amount",
    [
        ("yes_settlement_value_dollars", "0.00"),
        ("yes_value", 0),
        ("yes_value", False),
        ("settlement_value_dollars", "0"),
        ("settlement_value", 0),
    ],
)
def test_a_void_has_no_per_contract_payout(field, amount):
    void = MARKET | {"result": "void"}
    assert final_settlement(void, "DEMO", OPEN) == Settlement(datetime.fromisoformat(DONE), None)
    assert final_settlement(void | {field: amount}, "DEMO", OPEN) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("archive", [False, True])
@pytest.mark.parametrize(
    "row",
    [
        {"success": False},
        {"status": "active", "status_code": 206},
        {"result": "void", "empty_body": True},
        {"status": "disputed", "error": None},
        {"result": "void", "yes_value": False},
        {"result": "void", "settled_ts": "2020-02-01T20:30:00Z"},
        {"result": "void", "settlement_ts": None},
    ],
)
async def test_one_bad_row_invalidates_the_batch_even_when_no_payout_is_expected(archive, row):
    valid = MARKET | {"ticker": "OTHER"}
    invalid = MARKET | row
    client = Pages(page(valid), page(invalid)) if archive else Pages(page(valid, invalid))
    with pytest.raises(ValueError):
        await fetch_outcomes(client, ["DEMO", "OTHER"])
    assert len(client.calls) == 1 + int(archive)


@pytest.mark.asyncio
async def test_conflicting_win_stays_pending_until_a_clean_read(tmp_path, monkeypatch):
    monkeypatch.setattr(tracker, "DB_PATH", str(tmp_path / "demo.db"))
    tracker.log_signal("DEMO", "Fictional", "YES", 0.5, 0.6, "example")
    saved = tracker.get_pending_signals()
    assert len(saved) == 1
    stamp = datetime.now(timezone.utc).isoformat()
    row = MARKET | {"settlement_ts": stamp}
    reader = AsyncMock()
    reader.get_market.side_effect = [{"market": row | {"yes_value": 0}}, {"market": row}]
    monkeypatch.setattr(runner, "PublicMarkets", lambda: reader)
    with pytest.raises(ScanError):
        await runner.check_settlements(strict=True)
    assert tracker.get_pending_signals() == saved
    assert await runner.check_settlements(strict=True) == 1
    assert not tracker.get_pending_signals()
