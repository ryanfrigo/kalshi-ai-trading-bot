"""Account headlines must use reconciled cash. Synthetic examples only."""

from copy import deepcopy
from decimal import Context, ROUND_DOWN, localcontext
from fractions import Fraction

import pytest

from kalshi_toolbox.agent.edge import edge_report
from kalshi_toolbox.agent.learnings import reconcile_outcomes
from kalshi_toolbox.agent.settle import settlement_pnl


def example(*, yes=9, price=40, last=1, fee="0.01", n=10):
    rows = []
    payments = []
    for i in range(n):
        qty = last if i == n - 1 else 1
        ticker = f"DEMO-{i}"
        rows.append(
            dict(
                ticker=ticker,
                order_id=f"ord-{i}",
                side="yes",
                action="buy",
                count=qty,
                price=price / 100,
                est_prob=0.5,
                ts="2026-01-01T00:00:00Z",
                category="First" if i == 0 else "Other",
            )
        )
        raw = dict(
            ticker=ticker,
            event_ticker=f"EVENT-{i}",
            yes_count_fp=str(qty),
            no_count_fp="0",
            market_result="yes" if i < yes else "no",
            yes_total_cost_dollars=f"{price * qty / 100:.2f}",
            no_total_cost_dollars="0",
            fee_cost=fee,
            revenue_dollars=str(qty if i < yes else 0),
            settled_time="2026-01-02T00:00:00Z",
        )
        payments.append(settlement_pnl(raw))
    resolved, linked = reconcile_outcomes(rows, payments)
    assert linked == n
    return resolved, payments


def report(rows, paid):
    before = deepcopy((rows, paid))
    result = edge_report(rows, "2026-01-03", settlements=paid)
    assert before == (rows, paid)
    return result


@pytest.mark.parametrize("fee", ["0.010000", "0.010001", "0.015000"])
def test_positive_raw_gap_cannot_hide_break_even_or_loss_after_fees(fee):
    rows, paid = example(price=89, fee=fee)
    data = report(rows, paid)
    assert data["edge_vs_book"]["overall"]["edge_vs_book"] > 0
    assert "BEATING THE BOOK" not in data["verdict"]
    assert "after fees" in data["verdict"]
    expected = Fraction("0.1") - 10 * Fraction(fee)
    assert Fraction(data["settled_cash"]["net_dollars"]) == expected
    assert data["edge_vs_book"]["overall"]["pnl_per_contract"] == float(expected / 10)


def test_large_loss_outweighs_nine_small_winners_and_keeps_subgroup_costs():
    rows, paid = example(last=50)
    data = report(rows, paid)
    assert "BEATING THE BOOK" not in data["verdict"]
    ev = data["edge_vs_book"]
    assert ev["overall"]["edge_vs_book"] == 0.5
    assert ev["overall"]["pnl_per_contract"] == float(Fraction("-14.70") / 59)
    assert ev["by_side"]["yes"] == ev["overall"]
    assert ev["by_category"]["First"]["pnl_per_contract"] == 0.59
    assert ev["by_category"]["Other"]["pnl_per_contract"] == float(Fraction("-15.29") / 58)
    assert data["settled_cash"]["units"] == "59.00"
    assert data["settled_cash"]["net_dollars"] == "-14.700000"


def test_verified_subset_excludes_rows_whose_saved_outcomes_no_longer_match():
    rows, paid = example(yes=11, n=11)
    rows[-1]["outcome"]["pnl"] = 13.0
    data = report(rows, paid)
    assert "ATTRIBUTION REVIEW REQUIRED" in data["verdict"]
    assert data["n_forward"] == 11 and data["unverified_outcomes"] == 1
    assert data["n_scored"] == data["brier"]["n"] == data["log_loss"]["n"] == 10
    assert data["edge_vs_book"]["overall"]["n"] == 10
    assert data["settled_cash"]["net_dollars"] == "5.900000"


@pytest.mark.parametrize(
    "change",
    [
        {"submission_route": "simulation"},
        {"status": "pending"},
        {"voided": True},
        {"order_id": None},
        {"order_outcome": "outcome_unknown"},
        {"order_id": "ord-0"},
        {"count": 2.5},
    ],
)
def test_source_labels_cannot_substitute_for_the_receipts(change):
    rows, paid = example(yes=11, n=11)
    rows[-1].update(change)
    data = report(rows, paid)
    assert "ATTRIBUTION REVIEW REQUIRED" in data["verdict"]
    assert data["unverified_outcomes"] >= 1
    assert data["n_scored"] <= 10


def test_even_a_verified_looking_tag_cannot_replace_an_absent_settlement():
    rows, _ = example(yes=10)
    data = report(rows, [])
    assert "ATTRIBUTION REVIEW REQUIRED" in data["verdict"]
    assert data["n_forward"] == 10 and data["unverified_outcomes"] == 10
    assert data["n_scored"] == 0 and data["edge_vs_book"]["overall"] is None
    assert data["settled_cash"] is None


@pytest.mark.parametrize("event", ["ONE", None, "", "with space", 7])
def test_ten_trades_on_one_or_unknown_events_cannot_earn_a_positive_headline(event):
    rows, paid = example(yes=10)
    for rec in paid:
        rec["event"] = event
    data = report(rows, paid)
    assert "INSUFFICIENT DATA" in data["verdict"]
    assert "event" in data["verdict"].lower()
    assert data["n_scored"] == 10
    assert data["settled_cash"]["events"] == (1 if event == "ONE" else None)
    assert data["settled_cash"]["net_without_best_event"] == (
        "0.000000" if event == "ONE" else None
    )


def test_best_event_can_change_the_sign_without_changing_the_gross_gap():
    rows, paid = example(yes=11, n=11, last=20)
    data = report(rows, paid)
    assert "BEATING THE BOOK" in data["verdict"]
    assert "after fees" in data["verdict"]
    assert data["settled_cash"]["events"] == 11
    assert data["settled_cash"]["net_without_best_event"] == "5.900000"
    assert "EVENT-" not in str(data)
    with localcontext(Context(prec=1, rounding=ROUND_DOWN)):
        assert report(rows, paid) == data


def test_one_event_can_explain_the_entire_profit():
    rows, paid = example(price=89, fee="0.005")
    data = report(rows, paid)
    assert "BEATING THE BOOK" not in data["verdict"]
    assert "CONCENTRATED" in data["verdict"]
    assert data["settled_cash"]["net_dollars"] == "0.050000"
    assert data["settled_cash"]["net_without_best_event"] == "-0.055000"


def test_local_report_separates_scored_sample_from_all_account_payments():
    from kalshi_toolbox.agent.report import render_report
    from kalshi_toolbox.agent.settle import summarize_settlements

    rows, paid = example(last=50)
    extra = dict(paid[0], ticker="UNASSIGNED")
    text = render_report(
        date="2026-01-03",
        equity=None,
        settle_summary=summarize_settlements([*paid, extra]),
        edge=report(rows, [*paid, extra]),
        policy=None,
    )
    assert "Scored after verification | 10" in text
    assert "Distinct events | 10" in text
    assert "Net after fees | -$14.70" in text
    assert "Net without best event | -$15.29" in text
    assert "Net settlement P&L | -$14.11" in text
    assert "DEMO-" not in text and "ord-" not in text and "EVENT-" not in text


def test_sub_cent_losses_stay_visible_in_both_report_sections():
    from kalshi_toolbox.agent.report import render_report
    from kalshi_toolbox.agent.settle import summarize_settlements

    rows, paid = example(price=89, fee="0.010001")
    text = render_report(
        date="2026-01-03",
        equity=None,
        settle_summary=summarize_settlements(paid),
        edge=report(rows, paid),
        policy=None,
    )
    assert "Net after fees | -$0.00001" in text
    assert "Net settlement P&L | -$0.00001" in text


@pytest.mark.parametrize("at", [None, "2026-01-01", "2026-01-01T00:00:00", "2026-01-02T00:00:00Z"])
def test_a_loss_with_ambiguous_timing_prevents_cherry_picking_a_winning_sample(at):
    rows, paid = example(yes=10, n=11)
    rows[-1]["ts"] = at
    data = report(rows, paid)
    assert "TIMING REVIEW REQUIRED" in data["verdict"]
    assert data["n_scored"] == 10
    assert data["n_unknown"] + data["n_suspect"] == 1


def test_record_fallback_cannot_supply_an_absent_account_settlement_time():
    rows, paid = example(yes=10, n=11)
    rows[-1]["settled_time"] = rows[-1]["outcome"]["settled_time"]
    rows[-1]["outcome"]["settled_time"] = paid[-1]["settled_time"] = None
    data = report(rows, paid)
    assert "TIMING REVIEW REQUIRED" in data["verdict"]
    assert data["n_unknown"] == 1 and data["n_scored"] == 10


@pytest.mark.parametrize("field", ["order", "settlement"])
@pytest.mark.parametrize(
    "bad",
    [
        "2026-01-01T12:01:02.1234567Z",
        "2026-01-01T12:01:02+00:60",
        "2026-01-01T12:01:02+00:00:01",
        "2026-01-01T120102Z",
        "2026-01-01T12:01Z",
        "2026-01-01T12:01:02Z ",
        "2026-01-01T12:01:02,25Z",
    ],
)
def test_unrepresentable_or_malformed_account_time_leaves_the_result_unknown(field, bad):
    rows, paid = example(yes=10, n=11)
    if field == "order":
        rows[-1]["ts"] = bad
    else:
        rows[-1]["outcome"]["settled_time"] = paid[-1]["settled_time"] = bad
    data = report(rows, paid)
    assert data["n_settled"] == 11
    assert data["n_unknown"] == 1
    assert data["n_suspect"] == 0
    assert data["n_scored"] == data["n_forward"] == 10
    assert "TIMING REVIEW REQUIRED" in data["verdict"]


@pytest.mark.parametrize("microsecond, forward", [("000001", True), ("000000", False)])
def test_exact_offsets_preserve_subsecond_ordering_across_midnight(microsecond, forward):
    rows, paid = example(n=1)
    rows[0]["ts"] = "2026-01-01T19:00:00-05:00"
    instant = f"2026-01-02T05:30:00.{microsecond}+05:30"
    rows[0]["outcome"]["settled_time"] = paid[0]["settled_time"] = instant
    data = report(rows, paid)
    assert data["n_scored"] == data["n_forward"] == int(forward)
    assert data["n_unknown"] == 0
    assert data["n_suspect"] == int(not forward)


def test_event_stress_removes_two_related_markets_at_once():
    rows, paid = example(yes=11, n=11)
    paid[-1]["event"] = paid[0]["event"]
    data = report(rows, paid)
    assert data["settled_cash"]["events"] == 10
    assert data["settled_cash"]["net_without_best_event"] == "5.310000"


@pytest.mark.parametrize("prediction", [None, "0.4", True, -0.1, 1.1])
def test_unusable_forecasts_keep_all_verified_cash_and_cannot_earn_a_positive_headline(prediction):
    for size in (1, 50):
        rows, paid = example(last=size)
        original = report(rows, paid)
        rows[-1]["est_prob"] = prediction
        data = report(rows, paid)
        assert data["settled_cash"] == original["settled_cash"]
        assert data["edge_vs_book"] == original["edge_vs_book"]
        assert data["n_scored"] == 10
        assert data["brier"]["n"] == data["entry_comparison"]["n"] == 9
        assert data["forecast_coverage"]["missing" if prediction is None else "invalid"] == 1
        assert "BEATING" not in data["verdict"]
        if size == 1:
            assert "FORECAST REVIEW" in data["verdict"]
        else:
            assert data["settled_cash"]["net_dollars"] == "-14.700000"
            assert "NO MEASURED EDGE" in data["verdict"]


def test_unverified_forecast_never_enters_the_matched_comparison():
    rows, paid = example(n=11)
    rows[-1]["outcome"]["won"] = True
    rows[-1]["est_prob"] = True
    data = report(rows, paid)
    assert "ATTRIBUTION REVIEW" in data["verdict"]
    assert data["forecast_coverage"]["total"] == data["entry_comparison"]["n"] == 10
    assert data["forecast_coverage"]["invalid"] == 0
