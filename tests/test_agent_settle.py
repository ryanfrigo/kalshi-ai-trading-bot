"""Tests for settlement_pnl — realized outcome from Kalshi's authoritative
/portfolio/settlements records. won = held side matched market_result;
pnl = revenue - cost - fees. Records where no contracts were held are skipped."""
import pytest

from kalshi_toolbox.agent.settle import (
    fetch_settlements,
    load_settlements,
    record_settlements,
    series_category,
    settlement_pnl,
    settlement_to_record,
    summarize_settlements,
)


def test_no_won_profit():
    rec = {"ticker": "X", "event_ticker": "E", "market_result": "no",
           "no_count_fp": "16.00", "yes_count_fp": "0.00",
           "no_total_cost_dollars": "15.20", "yes_total_cost_dollars": "0.0",
           "revenue": 1600, "fee_cost": "0.0"}
    out = settlement_pnl(rec)
    assert out["held_side"] == "no" and out["count"] == 16
    assert out["won"] is True
    assert abs(out["pnl"] - 0.80) < 1e-9  # $16.00 revenue - $15.20 cost


def test_no_lost_full_loss():
    rec = {"ticker": "X", "market_result": "yes",
           "no_count_fp": "16.00", "yes_count_fp": "0.00",
           "no_total_cost_dollars": "15.20", "yes_total_cost_dollars": "0.0",
           "revenue": 0, "fee_cost": "0.0"}
    out = settlement_pnl(rec)
    assert out["won"] is False
    assert abs(out["pnl"] - (-15.20)) < 1e-9


def test_fees_subtracted():
    rec = {"ticker": "X", "market_result": "no",
           "no_count_fp": "100.00", "yes_count_fp": "0.00",
           "no_total_cost_dollars": "95.00", "yes_total_cost_dollars": "0.0",
           "revenue": 10000, "fee_cost": "0.50"}
    out = settlement_pnl(rec)
    assert abs(out["pnl"] - (100.0 - 95.0 - 0.50)) < 1e-9


def test_no_position_skipped():
    rec = {"ticker": "X", "market_result": "yes",
           "no_count_fp": "0.00", "yes_count_fp": "0.00",
           "revenue": 0, "fee_cost": "0.0"}
    assert settlement_pnl(rec) is None


# ---------------------------------------------------------------------------
# settlement -> journal-shaped record (feeds the Edge Policy from real outcomes)
# ---------------------------------------------------------------------------


def test_series_category_is_the_kalshi_series_prefix():
    assert series_category("KXCPI-26JUN-3.2") == "KXCPI"
    assert series_category("KXNBA-26-SAS") == "KXNBA"
    assert series_category("KXMAKEMARMAD-26-DUKE") == "KXMAKEMARMAD"
    assert series_category("") == ""
    assert series_category(None) == ""


def test_settlement_to_record_carries_side_category_and_outcome():
    s = {"ticker": "KXCPI-26JUN-3.2", "held_side": "yes", "count": 10,
         "won": False, "result": "no", "cost": 3.0, "revenue": 0.0,
         "fee": 0.0, "pnl": -3.0, "settled_time": "2026-06-20T00:00:00Z"}
    rec = settlement_to_record(s)
    assert rec["side"] == "yes"
    assert rec["category"] == "KXCPI"
    assert rec["outcome"] == {"won": False, "pnl": -3.0,
                              "settled_time": "2026-06-20T00:00:00Z"}
    assert rec["est_prob"] is None            # settlements carry no prediction
    assert rec["source"] == "settlement"      # provenance, NOT a blockable method
    assert "method" not in rec                # must not masquerade as a research method
    assert abs(rec["price"] - 0.30) < 1e-9     # cost/count = avg entry price


def test_settlement_to_record_skips_rows_without_a_held_side():
    assert settlement_to_record({"ticker": "X", "held_side": None,
                                 "result": "no", "won": False, "pnl": 0.0}) is None


def test_fractional_settlement_count_is_kept_and_prices_the_record():
    s = {"ticker": "KXCPI-26JUN-3.2", "held_side": "yes", "count": 2.5,
         "result": "yes", "cost": 1.0, "revenue": 2.50, "fee": 0.0, "pnl": 1.5}
    rec = settlement_to_record(s)
    assert rec["count"] == 2.5
    assert rec["price"] == pytest.approx(0.4)


def test_integral_settlement_count_stays_int():
    s = {"ticker": "KXCPI-26JUN-3.2", "held_side": "yes", "count": 3,
         "result": "yes", "cost": 1.2, "revenue": 3.00, "fee": 0.0, "pnl": 1.8}
    count = settlement_to_record(s)["count"]
    assert count == 3 and isinstance(count, int)


# ---------------------------------------------------------------------------
# fractional fixed-point counts from the settlements API ("0.40", "2.50")
# ---------------------------------------------------------------------------


def test_sub_contract_yes_position_is_kept():
    rec = {"ticker": "X", "market_result": "yes",
           "yes_count_fp": "0.40", "no_count_fp": "0.00",
           "yes_total_cost_dollars": "0.16", "no_total_cost_dollars": "0.0",
           "revenue": 40, "fee_cost": "0"}
    out = settlement_pnl(rec)
    assert out["held_side"] == "yes"
    assert out["count"] == pytest.approx(0.4)
    assert out["won"] is True
    assert out["pnl"] == pytest.approx(0.24)


def test_fractional_yes_count_prices_the_record():
    rec = {"ticker": "X", "market_result": "yes",
           "yes_count_fp": "2.50", "no_count_fp": "0.00",
           "yes_total_cost_dollars": "1.00", "no_total_cost_dollars": "0.0",
           "revenue": 250, "fee_cost": "0"}
    out = settlement_pnl(rec)
    assert out["count"] == pytest.approx(2.5)
    row = settlement_to_record(out)
    assert row["price"] == pytest.approx(0.40)
    assert row["count"] == pytest.approx(2.5)


def test_integral_no_count_stays_int():
    rec = {"ticker": "X", "market_result": "no",
           "yes_count_fp": "0.00", "no_count_fp": "16.00",
           "yes_total_cost_dollars": "0.0", "no_total_cost_dollars": "15.20",
           "revenue": 1600, "fee_cost": "0"}
    count = settlement_pnl(rec)["count"]
    assert count == 16 and isinstance(count, int)


def test_sub_contract_no_lost_full_loss():
    rec = {"ticker": "X", "market_result": "yes",
           "yes_count_fp": "0.00", "no_count_fp": "0.30",
           "yes_total_cost_dollars": "0.0", "no_total_cost_dollars": "0.15",
           "revenue": 0, "fee_cost": "0"}
    out = settlement_pnl(rec)
    assert out["held_side"] == "no"
    assert out["won"] is False
    assert out["count"] == pytest.approx(0.3)
    assert out["pnl"] == pytest.approx(-0.15)


# ---------------------------------------------------------------------------
# held side is the LARGER count, not merely "any yes"
# ---------------------------------------------------------------------------


def test_held_side_is_larger_no_count_when_both_sides_held():
    rec = {"ticker": "X", "market_result": "no",
           "yes_count_fp": "0.30", "no_count_fp": "2.00",
           "no_total_cost_dollars": "1.00", "yes_total_cost_dollars": "0.10",
           "revenue": 200, "fee_cost": "0"}
    out = settlement_pnl(rec)
    assert out["held_side"] == "no"
    assert out["count"] == 2
    assert out["mixed_sides"] and out["won"] is None


def test_held_side_is_larger_yes_count_when_both_sides_held():
    rec = {"ticker": "X", "market_result": "yes",
           "yes_count_fp": "3.00", "no_count_fp": "1.00",
           "yes_total_cost_dollars": "1.50", "no_total_cost_dollars": "0.40",
           "revenue": 300, "fee_cost": "0"}
    out = settlement_pnl(rec)
    assert out["held_side"] == "yes"
    assert out["count"] == 3
    assert out["mixed_sides"] and out["won"] is None




def test_record_settlements_never_books_the_same_settlement_twice(tmp_path):
    # The policy's block signal reads this log; a double-booked loss would count twice.
    path = str(tmp_path / "s.jsonl")
    a = {"ticker": "A", "settled_time": "t1", "won": False, "pnl": -1.0,
         "held_side": "yes", "count": 2, "result": "no", "cost": 1.0, "fee": 0, "revenue": 0}
    b = {"ticker": "B", "settled_time": "t1", "won": True, "pnl": 0.5,
         "held_side": "no", "count": 1, "result": "no", "cost": 0.5, "fee": 0, "revenue": 1}
    assert record_settlements([a], path) == [a]
    assert record_settlements([a, b], path) == [b]
    assert record_settlements([a, b], path) == []
    assert load_settlements(path) == [a, b]


def test_load_settlements_skips_a_torn_line_and_keeps_the_rest(tmp_path):
    p = tmp_path / "s.jsonl"
    assert load_settlements(str(p)) == []
    p.write_text('{"ticker": "A"}\n{"ticker": "B", "settl\n\n{"ticker": "C"}\n')
    assert load_settlements(str(p)) == [{"ticker": "A"}, {"ticker": "C"}]


async def test_fetch_settlements_follows_the_cursor_until_it_runs_out():
    pages = [{"settlements": [{"ticker": "A"}], "cursor": "c1"},
             {"settlements": [{"ticker": "B"}], "cursor": ""}]
    calls = []

    class FakeKalshi:
        async def _make_authenticated_request(self, method, path, params=None):
            calls.append((method, path, dict(params)))
            return pages[len(calls) - 1]

    out = await fetch_settlements(FakeKalshi(), limit=500)
    assert out == [{"ticker": "A"}, {"ticker": "B"}]
    assert calls == [
        ("GET", "/trade-api/v2/portfolio/settlements", {"limit": 200, "subaccount": 0}),
        ("GET", "/trade-api/v2/portfolio/settlements", {"limit": 200, "subaccount": 0, "cursor": "c1"}),
    ]


def test_summarize_settlements_splits_wins_and_pnl_by_held_side():
    rows = [
        dict(held_side="no", won=True, pnl=0.25, result="no", count=1, cost=0.75, fee=0, revenue=1),
        dict(held_side="no", won=False, pnl=-2.0, result="yes", count=4, cost=2, fee=0, revenue=0),
        dict(held_side="yes", won=True, pnl=1.0, result="yes", count=2, cost=1, fee=0, revenue=2),
    ]
    s = summarize_settlements(rows)
    assert s["n"] == 3 and s["wins"] == 2 and s["pnl"] == -0.75
    assert s["by_side"] == {"no": {"n": 2, "binary_n": 2, "wins": 1, "pnl": -1.75},
                            "yes": {"n": 1, "binary_n": 1, "wins": 1, "pnl": 1.0}}
    assert summarize_settlements([])["win_rate"] is None


_SETTLED = {"ticker": "X", "market_result": "no", "no_count_fp": "2", "yes_count_fp": "0",
            "no_total_cost_dollars": "1.80", "yes_total_cost_dollars": "0.00",
            "revenue": 200, "fee_cost": "0.01"}


@pytest.mark.parametrize("bad", [{"fee_cost": "n/a"}, {"fee_cost": None}, {"fee_cost": "NaN"},
                                 {"no_total_cost_dollars": ""}, {"no_count_fp": "Infinity"},
                                 {"revenue_dollars": "0.01"}, {"revenue": False}])
def test_invalid_numbers_cannot_turn_into_apparent_profit(bad):
    with pytest.raises(ValueError):
        settlement_pnl({**_SETTLED, **bad})


def test_scalar_revenue_keeps_fractional_cents_without_counting_a_binary_loss():
    raw = {**_SETTLED, "market_result": "scalar", "revenue": 181, "revenue_dollars": "1.8199"}
    out = settlement_pnl(raw)
    assert out["won"] is None and out["pnl"] == 0.0099
    raw.pop("revenue")
    assert settlement_pnl(raw) == out
    binary = settlement_pnl(_SETTLED)
    # A single market cannot produce both the scalar and the binary receipt.
    with pytest.raises(ValueError, match="Changed settlement"):
        summarize_settlements([out, binary])
    summary = summarize_settlements([out, dict(binary, ticker="BINARY")])
    assert summary["pnl"] == 0.1999 and summary["win_rate"] == 1
    assert summary["n"] == 2 and summary["binary_n"] == 1


def test_settlements_in_same_response_are_idempotent_and_corrections_require_review(tmp_path):
    path = str(tmp_path / "s.jsonl")
    row = settlement_pnl(_SETTLED)
    assert record_settlements([row, row], path) == [row]
    with pytest.raises(ValueError, match="Changed settlement"):
        record_settlements([{**row, "pnl": 1.0}], path)
    assert load_settlements(path) == [row]


async def test_fetch_settlements_stops_at_the_limit_and_at_the_page_cap():
    calls = []

    class FakeKalshi:
        async def _make_authenticated_request(self, method, path, params=None):
            calls.append(dict(params))
            return {"settlements": [{"ticker": "A"}], "cursor": "more"}

    assert len(await fetch_settlements(FakeKalshi(), limit=1)) == 1
    assert len(calls) == 1
    calls.clear()
    with pytest.raises(ValueError, match="cursor"):
        await fetch_settlements(FakeKalshi(), limit=10_000)
    assert len(calls) == 2

    class ManyPages:
        async def _make_authenticated_request(self, method, path, params=None):
            calls.append(params)
            return {"settlements": [], "cursor": str(len(calls))}

    calls.clear()
    with pytest.raises(ValueError, match="page limit"):
        await fetch_settlements(ManyPages(), limit=10_000)
    assert len(calls) == 10
