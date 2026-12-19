"""Pure checks for source schema changes, missing data and real zero quotes."""
import pytest

from kalshi_toolbox.data.corpus import snapshot_rows
from kalshi_toolbox.utils.pagination import PaginationError

TS = "2026-07-04T12:00:00+00:00"


def _event(cat="Politics", markets=None):
    return {"category": cat, "markets": markets or []}


def _market(ticker="KXFOO-27", **over):
    m = {
        "ticker": ticker,
        "status": "active",
        "yes_ask_dollars": "0.12",
        "yes_bid_dollars": "0.10",
        "no_ask_dollars": "0.90",
        "no_bid_dollars": "0.88",
        "last_price_dollars": "0.11",
        "volume_24h_fp": "1500.00",
        "volume_fp": "9000.00",
        "open_interest_fp": "300.00",
        "close_time": "2026-12-31T00:00:00Z",
    }
    m.update(over)
    return m


def test_one_row_per_market_with_full_schema():
    rows = snapshot_rows([_event(markets=[_market()])], TS)
    assert len(rows) == 1
    r = rows[0]
    assert r == {
        "ts": TS, "ticker": "KXFOO-27", "cat": "Politics",
        "yes_ask": 0.12, "yes_bid": 0.10, "no_ask": 0.90, "no_bid": 0.88,
        "last": 0.11, "vol24": 1500.0, "vol": 9000.0, "oi": 300.0,
        "close": "2026-12-31T00:00:00Z",
    }


def test_timestamp_is_stamped_verbatim():
    # The pure path must never read the clock — the caller owns the timestamp.
    rows = snapshot_rows([_event(markets=[_market()])], "STAMP")
    assert rows[0]["ts"] == "STAMP"


def test_category_inherited_from_parent_event():
    rows = snapshot_rows([_event(cat="Crypto", markets=[_market()])], TS)
    assert rows[0]["cat"] == "Crypto"


def test_missing_ticker_refuses_the_capture():
    with pytest.raises(PaginationError):
        snapshot_rows([_event(markets=[_market(ticker=""), _market("KXBAR-27")])], TS)


@pytest.mark.parametrize("field", [
    "yes_bid_dollars", "no_bid_dollars", "yes_ask_dollars", "no_ask_dollars",
    "last_price_dollars", "volume_fp", "volume_24h_fp", "open_interest_fp",
    "close_time", "status",
])
def test_missing_required_field_is_not_a_quiet_book(field):
    market = _market()
    market.pop(field)
    with pytest.raises(PaginationError):
        snapshot_rows([_event(markets=[market])], TS)


@pytest.mark.parametrize("value", [True, None, "", "1e-4", "0.12345", 12, "NaN", "-0.2", "1.01", 0.4])
def test_wrong_price_type_or_unit_fails_closed(value):
    with pytest.raises(PaginationError):
        snapshot_rows([_event(markets=[_market(yes_bid_dollars=value)])], TS)


def test_explicit_zero_and_subpenny_are_preserved_without_inventing_depth():
    row, = snapshot_rows([_event(markets=[_market(yes_bid_dollars="0.0000",
                        no_ask_dollars="1.0000", yes_ask_dollars="0.1234", no_bid_dollars="0.8766")])], TS)
    assert row["yes_bid"] == 0 and row["yes_ask"] == 0.1234
    assert "yes_bid_size_fp" not in row


def test_known_inactive_children_are_omitted_and_unrecognized_status_is_rejected():
    event = _event(markets=[_market("NOT-OPEN", status="inactive"), _market("OPEN")])
    assert [r["ticker"] for r in snapshot_rows([event], TS)] == ["OPEN"]
    event["markets"][0]["status"] = "unknown-new-status"
    with pytest.raises(PaginationError):
        snapshot_rows([event], TS)


def test_multiple_events_flattened():
    events = [
        _event(cat="A", markets=[_market("KXA1"), _market("KXA2")]),
        _event(cat="B", markets=[_market("KXB1")]),
    ]
    rows = snapshot_rows(events, TS)
    assert [r["ticker"] for r in rows] == ["KXA1", "KXA2", "KXB1"]
    assert [r["cat"] for r in rows] == ["A", "A", "B"]


def test_empty_input_yields_no_rows():
    assert snapshot_rows([], TS) == []
    assert snapshot_rows([_event(markets=[])], TS) == []
