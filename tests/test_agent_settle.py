"""Tests for settlement_pnl — realized outcome from Kalshi's authoritative
/portfolio/settlements records. won = held side matched market_result;
pnl = revenue - cost - fees. Records where no contracts were held are skipped."""
import pytest

from kalshi_toolbox.agent.settle import settlement_pnl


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
from kalshi_toolbox.agent.settle import series_category, settlement_to_record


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
         "result": "yes", "cost": 1.0, "revenue": 250.0, "fee": 0.0, "pnl": 1.5}
    rec = settlement_to_record(s)
    assert rec["count"] == 2.5
    assert rec["price"] == pytest.approx(0.4)


def test_integral_settlement_count_stays_int():
    s = {"ticker": "KXCPI-26JUN-3.2", "held_side": "yes", "count": 3,
         "result": "yes", "cost": 1.2, "revenue": 300.0, "fee": 0.0, "pnl": 1.8}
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
    assert out["won"] is True


def test_held_side_is_larger_yes_count_when_both_sides_held():
    rec = {"ticker": "X", "market_result": "yes",
           "yes_count_fp": "3.00", "no_count_fp": "1.00",
           "yes_total_cost_dollars": "1.50", "no_total_cost_dollars": "0.40",
           "revenue": 300, "fee_cost": "0"}
    out = settlement_pnl(rec)
    assert out["held_side"] == "yes"
    assert out["count"] == 3
    assert out["won"] is True


from kalshi_toolbox.agent.settle import (fetch_settlements, load_settlements,
                              record_settlements, summarize_settlements)


def test_record_settlements_never_books_the_same_settlement_twice(tmp_path):
    # The policy's block signal reads this log; a double-booked loss would count twice.
    path = str(tmp_path / "s.jsonl")
    a = {"ticker": "A", "settled_time": "t1", "won": False, "pnl": -1.0}
    b = {"ticker": "B", "settled_time": "t1", "won": True, "pnl": 0.5}
    assert record_settlements([a], path) == [a]
    assert record_settlements([a, b], path) == [b]
    assert record_settlements([a, b], path) == []
    assert load_settlements(path) == [a, b]


def test_settlement_batch_deduplicates_new_rows_and_refuses_damaged_storage(tmp_path):
    p = tmp_path / "s.jsonl"
    row = {"ticker": "A", "settled_time": "t1", "pnl": 1}
    assert record_settlements([row, dict(row)], str(p)) == [row]
    with p.open("ab") as f:
        f.write(b"{")
    damaged = p.read_bytes()
    with pytest.raises(ValueError):
        record_settlements([dict(row, ticker="B")], str(p))
    assert p.read_bytes() == damaged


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

    out = await fetch_settlements(FakeKalshi())
    assert out == [{"ticker": "A"}, {"ticker": "B"}]
    assert calls == [
        ("GET", "/trade-api/v2/portfolio/settlements", {"limit": 200}),
        ("GET", "/trade-api/v2/portfolio/settlements", {"limit": 200, "cursor": "c1"}),
    ]


def test_summarize_settlements_splits_wins_and_pnl_by_held_side():
    rows = [{"held_side": "no", "won": True, "pnl": 0.25},
            {"held_side": "no", "won": False, "pnl": -2.0},
            {"held_side": "yes", "won": True, "pnl": 1.0}]
    s = summarize_settlements(rows)
    assert s["n"] == 3 and s["wins"] == 2 and s["pnl"] == -0.75
    assert s["by_side"] == {"no": {"n": 2, "wins": 1, "pnl": -1.75},
                            "yes": {"n": 1, "wins": 1, "pnl": 1.0}}
    assert summarize_settlements([])["win_rate"] is None


def test_a_non_numeric_field_reads_as_zero_not_a_crash():
    rec = {"ticker": "X", "market_result": "no", "no_count_fp": "2",
           "no_total_cost_dollars": "1.80", "revenue": 200, "fee_cost": "n/a"}
    out = settlement_pnl(rec)
    assert out["fee"] == 0.0
    assert out["pnl"] == 0.2


@pytest.mark.parametrize("total", [1000, 10_001])
async def test_fetch_settlements_reads_every_page(total):
    class FakeKalshi:
        async def _make_authenticated_request(self, method, path, params=None):
            start = int(params.get("cursor") or 0)
            end = start + params["limit"]
            rows = [{"ticker": f"T{i}"} for i in range(start, min(end, total))]
            return {"settlements": rows, "cursor": str(end) if end < total else ""}

    assert len(await fetch_settlements(FakeKalshi())) == total


@pytest.mark.parametrize("last", [
    {"settlements": [{"ticker": "B"}]},                   # no cursor: the end is not confirmed
    {"settlements": [{"ticker": "B"}], "cursor": "c1"},   # a repeated cursor
    {"cursor": ""},                                       # no rows
    {"error": "503"},
])
async def test_an_incomplete_settlement_pull_raises(last):
    pages = [{"settlements": [{"ticker": "A"}], "cursor": "c1"}, last]

    class FakeKalshi:
        async def _make_authenticated_request(self, method, path, params=None):
            return pages.pop(0)

    with pytest.raises(RuntimeError):
        await fetch_settlements(FakeKalshi())


async def test_a_cursor_that_never_runs_out_raises():
    calls = []

    class FakeKalshi:
        async def _make_authenticated_request(self, method, path, params=None):
            calls.append(params)
            return {"settlements": [{"ticker": "A"}], "cursor": f"c{len(calls)}"}

    with pytest.raises(RuntimeError, match="more than 5000 pages"):
        await fetch_settlements(FakeKalshi())


# ---------------------------------------------------------------------------
# void and scalar markets have no winning side
# ---------------------------------------------------------------------------

def _undecided(result, revenue=900, ticker="KXA-1"):
    return {"ticker": ticker, "market_result": result, "yes_count_fp": "10", "no_count_fp": "0",
            "yes_total_cost_dollars": "9", "no_total_cost_dollars": "0", "revenue": revenue,
            "fee_cost": "0", "settled_time": "2026-06-20T00:00:00Z"}


@pytest.mark.parametrize("result,revenue,pnl", [("void", 900, 0.0), ("scalar", 1300, 4.0)])
def test_a_settlement_without_a_winner_keeps_its_pnl_and_has_no_win_or_loss(result, revenue, pnl):
    out = settlement_pnl(_undecided(result, revenue))
    assert out["won"] is None and out["pnl"] == pnl
    outcome = settlement_to_record(out)["outcome"]
    assert outcome["won"] is None and outcome["pnl"] == pnl


def test_the_win_rate_covers_yes_and_no_results_only():
    won = dict(_undecided("yes", 1000), ticker="KXA-2")
    rows = [settlement_pnl(r) for r in (_undecided("void"), _undecided("scalar", 1300), won)]
    s = summarize_settlements(rows)
    assert (s["n"], s["wins"], s["win_rate"], s["pnl"]) == (3, 1, 1.0, 5.0)
    # Rows saved by earlier releases hold won=False. The result decides.
    saved = [dict(r, won=False) if r["won"] is None else r for r in rows]
    assert summarize_settlements(saved) == s
    assert summarize_settlements(rows[:1])["win_rate"] is None
