"""A later win must not erase an earlier loss between recorded quotes."""
import base64
import hashlib
import json
import re
from datetime import timedelta
from itertools import permutations

import pytest

from kalshi_toolbox.sim import SimExchange, format_report, replay, summarize
from kalshi_toolbox.sim.review import render_review
from tests.test_sim import T0, buy_yes, outcome, row


def batch(*, first=0, last=1, first_at=2, last_at=4):
    return {"LATE": outcome(last, day=last_at), "EARLY": outcome(first, day=first_at)}


def inputs():
    return [(T0, [row("LATE"), row("EARLY")])]


async def test_interim_export_is_numeric_only_and_only_the_bundled_script_can_run():
    result = await replay(inputs(), buy_yes, batch())
    review = render_review([(result, summarize(result))])
    active = re.findall(r"<script>(.*?)</script>", review, flags=re.S)
    assert len(active) == 1
    digest = base64.b64encode(hashlib.sha256(active[0].encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in review
    assert "script-src 'unsafe-inline'" not in review
    assert 'id="payoutToggle"' in review
    packed = re.search(r'<script id="data" type="application/json">(.*?)</script>', review)[1]
    assert all(x not in packed for x in ("EARLY", "LATE", "2030-", "15:00:00"))
    data = json.loads(packed)["runs"][0]
    assert data["curve"] == [1000, 999.26, 1001.66]
    assert data["interim"] == [[1, 995.46]]
    assert data["max_drawdown_with_settlements_pct"] == 0.5


@pytest.mark.parametrize("bad", ["PRIVATE", float("inf"), float("nan")])
async def test_invalid_interim_data_stays_out_of_reports(bad):
    result = await replay(inputs(), buy_yes, batch())
    summary = summarize(result)
    result.settlement_points.append((1, bad))
    with pytest.raises(ValueError):
        render_review([(result, summary)])


@pytest.mark.parametrize("early,late,interim,maximum", [(0, 1, 995.46, 0.5), (1, 0, 1005.46, 0.4)])
async def test_payout_order_changes_risk_for_identical_trades_and_final_equity(
    early, late, interim, maximum
):
    result = await replay(inputs(), buy_yes, batch(first=early, last=late))
    assert result.equity_curve == [("start", 1000), ("2030-01-01", 999.26), ("final", 1001.66)]
    assert result.settlement_points == [(1, interim)]
    s = summarize(result)
    assert s["max_drawdown_pct"] == 0.1
    assert s["max_drawdown_with_settlements_pct"] == maximum
    assert s["interim_settlements"] == 1
    assert s["closed_pnl"] == 1.66
    assert "interim payout" in format_report(s)


async def test_simultaneous_closures_aggregate_before_the_curve_moves():
    payouts = batch(first_at=2, last_at=2)
    payouts["LATE"]["settled_ts"] = "2030-01-03T10:00:00-05:00"
    result = await replay(inputs(), buy_yes, payouts)
    assert result.settlement_points == []
    assert summarize(result)["max_drawdown_with_settlements_pct"] == 0.1
    assert "interim payout" not in format_report(summarize(result))


async def test_marks_are_carried_from_prior_snapshot_not_borrowed_from_next_one():
    # A new quote for LATE will fall from 38 to 5. Only the day-3 snapshot may see it.
    days = inputs() + [(T0 + timedelta(days=3), [row("LATE", day=3, yes_bid=0.05)])]
    seen = []
    result = await replay(days, buy_yes, batch(), on_day=seen.append)
    assert result.settlement_points == [(1, 995.46)]
    assert result.equity_curve[2][1] == 992.16
    assert [r["equity"] for r in seen] == [999.26, 992.16]
    assert len(result.entries) == 2 and result.days == 2
    assert summarize(result)["max_drawdown_with_settlements_pct"] == 0.8


async def test_combines_equal_times_and_does_not_order_them_against_an_observation():
    days = inputs() + [(T0 + timedelta(days=3), [])]
    for day in [2, 3]:
        result = await replay(days, buy_yes, batch(first_at=day, last_at=day))
        assert result.settlement_points == ([(1, 1001.66)] if day == 2 else [])
        assert result.equity_curve[2][1] == 1001.66


async def test_different_intervals_contribute_to_one_peak_and_one_trough():
    # First credit raises equity. The snapshot at day three keeps the same marks.
    # The following debit occurs before the last recovery.
    days = [(T0, [row("A"), row("B"), row("C")]), (T0 + timedelta(days=3), [])]
    result = await replay(
        days, buy_yes, {"A": outcome(1, 2), "B": outcome(0, 4), "C": outcome(1, 6)}
    )
    assert result.settlement_points == [(1, 1005.09), (2, 1001.29)]
    s = summarize(result)
    assert s["interim_settlements"] == 2
    assert s["max_drawdown_with_settlements_pct"] == 0.4
    assert s["max_drawdown_pct"] == 0.1
    assert result.end_equity == 1007.49


async def test_grouped_simulator_points_are_integer_cents_and_do_not_trigger_early_credits():
    ex = SimExchange()
    ex.load_day(T0, [row("LATE"), row("EARLY")])
    for name in ("LATE", "EARLY"):
        await ex.place_order(ticker=name, side="yes", action="buy", count=10, type_="market")
    before = ex.equity_cents()
    assert ex.settle_with_equity(batch()) == ([], [])
    assert ex.equity_cents() == before
    done, points = ex.settle_with_equity(batch(), final=True)
    assert [trade["ticker"] for trade in done] == ["EARLY", "LATE"]
    assert points == [(T0 + timedelta(days=2), 99546), (T0 + timedelta(days=4), 100166)]
    assert all(type(amount) is int for _, amount in points)
    assert ex.equity_cents() == points[-1][1]


async def test_no_payout_or_just_one_after_last_snapshot_adds_no_duplicate():
    for payouts in [{}, {"EARLY": outcome(1, day=4)}]:
        result = await replay(inputs(), buy_yes, payouts)
        s = summarize(result)
        assert s["max_drawdown_with_settlements_pct"] == s["max_drawdown_pct"]
        assert s["interim_settlements"] == 0
        assert result.settlement_points == []


@pytest.mark.parametrize("names", list(permutations("ABCD")))
async def test_ledger_agrees_for_every_insertion_order_across_tied_payouts(names):
    # The entry marks are 38 cents. Day two replaces two marks with $1.25.
    # Day three removes one 38-cent mark. The last lot remains open.
    ex = SimExchange()
    ex.load_day(T0, [row(name) for name in names])
    for ticker in names:
        await ex.place_order(ticker=ticker, side="yes", action="buy", count=1, type_="market")
    start = ex.equity_cents()
    payouts = {"A": outcome(1, 2), "B": outcome(0.25, 2), "C": outcome(0, 3)}
    _, points = ex.settle_with_equity(payouts, final=True)
    assert points == [
        (T0 + timedelta(days=2), start + 49),
        (T0 + timedelta(days=3), start + 11),
    ]
    assert list(ex.positions) == ["D"]
    assert ex.equity_cents() == start + 11
    assert ex.settle_with_equity(payouts, final=True) == ([], [])
    assert ex.equity_cents() == start + 11
