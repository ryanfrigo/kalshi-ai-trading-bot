"""Private Markdown uses typed evidence, redacted labels and the highest observed peak."""

from decimal import Inexact, localcontext

import pytest

from tests.test_agent_report import _edge, _equity, _policy, _render, _settle_summary

CANARY = "FICTIONAL-NOTE"
TITLE = CANARY + "\n## Another heading | extra cell"


@pytest.mark.parametrize(
    "old,active,current,expected",
    [
        (200000, 250000, 230000, "$2,500.00) | 8.0%"),
        (200000, 250000, 260000, "$2,600.00) | 0.0%"),
        (280000, 250000, 230000, "$2,800.00) | 17.9%"),
        (200000, 200000, 200000, "$2,000.00) | 0.0%"),
        (200000, 250000, 0, "$2,500.00) | 100.0%"),
    ],
)
def test_drawdown_uses_highest_of_earlier_current_and_observed_peaks(
    old, active, current, expected
):
    eq = _equity()
    eq.update(
        equity=current / 100,
        cash=current / 100,
        portfolio=0,
        rebase={"date": "2026-06-25", "prior_peak_cents": old},
    )
    eq["governor"].update(peak_equity_cents=active, current_equity_cents=current)
    with localcontext() as math:
        math.prec = 3
        math.traps[Inexact] = True
        report = _render(equity=eq)
    assert "Drawdown from all-time peak (" + expected + " |" in report
    assert "flows" in report.lower()
    assert " | -" not in next(line for line in report.splitlines() if "all-time peak (" in line)


@pytest.mark.parametrize("field", ["prior_peak_cents", "peak_equity_cents"])
@pytest.mark.parametrize("bad", [None, False, 0, -1, 1.5, "30000", TITLE, 10**400])
def test_an_unverifiable_peak_cannot_be_presented_as_an_all_time_high(field, bad):
    eq = _equity()
    eq["rebase"] = {"date": "2026-06-25", "prior_peak_cents": 200000}
    eq["governor"]["peak_equity_cents"] = 170000
    (eq["rebase"] if field == "prior_peak_cents" else eq["governor"])[field] = bad
    report = _render(equity=eq)
    assert "Drawdown from all-time peak (" not in report
    assert "Peak history unavailable" in report and CANARY not in report


@pytest.mark.parametrize("field", ["cash", "equity"])
@pytest.mark.parametrize("value", [None, True, float("nan"), -1, 10**400, float("inf"), TITLE])
def test_invalid_cash_values_never_default_to_zero_or_nan(field, value):
    eq = _equity()
    eq[field] = value
    report = _render(equity=eq)
    assert "| Equity | unavailable" in report and "| Cash | unavailable" in report
    assert "Equity change today" not in report and "Drawdown from peak" not in report
    assert CANARY not in report


def test_missing_account_fields_are_unknown_instead_of_zero():
    report = _render(equity={"governor": {"halted": True}})
    assert "| Equity | unavailable" in report and "| Cash | unavailable" in report
    assert "| Open positions | unavailable" in report and "Equity change today" not in report


def test_missing_preview_baseline_does_not_certify_a_peak_after_a_rebase():
    eq = _equity()
    eq["rebase"] = {"date": "2026-06-25", "prior_peak_cents": 200000}
    eq["governor"].update(
        preview=True,
        halted=True,
        reasons=["BASELINE_STALE"],
        peak_equity_cents=None,
        daily_pnl_cents=None,
        drawdown_pct=None,
    )
    report = _render(equity=eq)
    assert "Drawdown from all-time peak (" not in report and "Peak history unavailable" in report


def test_a_snapshot_and_governor_that_disagree_cannot_support_daily_figures():
    eq = _equity()
    eq["governor"]["current_equity_cents"] = 12345
    eq["rebase"] = {"date": "2026-06-25", "prior_peak_cents": 200000}
    report = _render(equity=eq)
    assert "Equity change today" not in report
    assert "Drawdown" not in report and "Peak history unavailable" in report
    assert "Governor halted | no" not in report


@pytest.mark.parametrize(
    "label",
    [CANARY, TITLE, "![caption](https://example.invalid/pixel)", "\x1b[31mtest", "a\u202eb"],
)
@pytest.mark.parametrize("dimension", ["method", "category"])
def test_private_rule_labels_do_not_reach_markdown_but_counts_and_losses_survive(label, dimension):
    policy = _policy()
    policy["blocks"][0].update(label=label, dimension=dimension)
    report = _render(policy=policy)
    assert label not in report
    assert f"| {dimension} #1 | 6 | -$12.50 |" in report
    assert policy["blocks"][0]["label"] == label


def test_unknown_text_cannot_become_headings_or_extra_table_rows():
    policy = _policy()
    policy["meta"].update(generated_date=TITLE, settled_n=TITLE)
    policy["blocks"][0].update(dimension=TITLE, n=TITLE)
    policy["haircuts"][0].update(band=TITLE, n=TITLE)
    equity = _equity()
    equity["rebase"] = {"date": TITLE, "prior_peak_cents": 50000}
    equity["governor"]["drawdown_pct"] = TITLE
    edge = _edge(TITLE)
    edge["calibration_table"][0].update(bucket=TITLE)
    totals = _settle_summary()
    totals["by_side"][TITLE] = totals["by_side"].pop("yes")
    report = _render(date=TITLE, equity=equity, settle_summary=totals, edge=edge, policy=policy)
    assert CANARY not in report and "Another heading" not in report
    assert "REVIEW REQUIRED" in report and "unknown" in report
    assert "| UNKNOWN | 40 | 40 |" in report and "-$90.00" in report


@pytest.mark.parametrize("alias", ["band", "bucket"])
def test_band_labels_are_derived_from_numbers(alias):
    policy = _policy()
    edge = _edge()
    target = policy["haircuts"][0] if alias == "band" else edge["calibration_table"][0]
    target[alias] = TITLE
    report = _render(edge=edge, policy=policy)
    assert CANARY not in report
    assert "[0.95,1.00]" in report and "[0.80,0.90)" in report


def test_optional_policy_metadata_never_invents_a_sample_or_a_break_even_result():
    p = {"blocks": [{"dimension": "method", "label": CANARY}], "haircuts": [{"shrink_to": 0.62}]}
    report = _render(policy=p)
    assert CANARY not in report and "| method #1 | unknown | unknown |" in report
    assert "0 settled trades" not in report
    assert "shrink to 62%" in report and "gap unknown" in report


@pytest.mark.parametrize(
    "wrong",
    [
        {"daily_pnl_cents": -1999},
        {"sod_equity_cents": 0},
        {"sod_equity_cents": 110001},
        {"peak_equity_cents": True},
        {"peak_equity_cents": None},
        {"drawdown_pct": 15.01},
        {"drawdown_pct": float("inf")},
        {"drawdown_pct": True},
    ],
)
def test_checkable_governor_inputs_cannot_support_inconsistent_claims(wrong):
    baseline = dict(
        peak_equity_cents=120000,
        current_equity_cents=102000,
        sod_equity_cents=104000,
        daily_pnl_cents=-2000,
        drawdown_pct=15.0,
        halted=False,
    )
    eq = dict(equity=1020.0, cash=1000.0, positions=[{"ticker": "DEMO"}], governor=baseline)
    ok = _render(equity=eq)
    assert "Equity change today | -$20.00" in ok and "Drawdown from peak | 15.0%" in ok
    held = _render(equity={**eq, "governor": {**baseline, **wrong}})
    assert "Equity change today" not in held and "Drawdown from peak" not in held
    assert "Governor halted | unknown" in held and "Verify the saved baseline" in held


def test_rounding_to_two_decimal_places_does_not_dispute_a_valid_report():
    eq = _equity()
    eq.update(equity=1000.0, cash=1000.0, portfolio=0)
    eq["governor"].update(
        peak_equity_cents=120000,
        current_equity_cents=100000,
        sod_equity_cents=101000,
        daily_pnl_cents=-1000,
        drawdown_pct=16.67,
    )
    assert "| Drawdown from peak | 16.67% |" in _render(equity=eq)


def test_non_numeric_sample_inputs_are_not_rendered_as_raw_text():
    edge = _edge()
    edge.update(
        n_settled=TITLE,
        n_scored=TITLE,
        forecast_coverage={
            "valid": TITLE,
            "missing": TITLE,
            "invalid": TITLE,
            "invalid_outcomes": TITLE,
            "total": TITLE,
            "paired": TITLE,
        },
        settled_cash={
            "units": TITLE,
            "events": TITLE,
            "net_dollars": "-1.0000",
            "net_without_best_event": None,
        },
    )
    edge["brier"]["n"] = TITLE
    report = _render(edge=edge)
    assert "Another heading" not in report and CANARY not in report
    assert "Valid forecasts | unknown of unknown" in report
    assert "Net after fees | -$1.00" in report


def test_equity_delta_cannot_be_labeled_as_trading_profit():
    account = _render().split("## Edge verdict", 1)[0]
    assert "| Equity change today | +$9.37 |" in account
    assert "Day P&L" not in account
    assert "deposits" in account.lower() and "withdrawals" in account.lower()


def incomplete_report(changes):
    eq = _equity()
    eq["rebase"] = {"date": "2026-06-25", "prior_peak_cents": 200000}
    report = _render(equity={**eq, **changes}).split("## Edge verdict", 1)[0]
    assert "Account review required" in report
    assert CANARY not in report and "Another heading" not in report
    assert "Equity change today" not in report and "Day P&L" not in report
    assert "Governor halted | no" not in report
    assert "| Drawdown" not in report
    return report


@pytest.mark.parametrize("value", [599.99, 600.01, 600.005, -1, True, None, TITLE, float("nan")])
def test_report_requires_cash_plus_any_supplied_mark_to_match_equity(value):
    report = incomplete_report({"portfolio": value})
    assert "| Equity | unavailable" in report and "| Cash | unavailable" in report


@pytest.mark.parametrize(
    "errors", [["position " + TITLE], ["resting_orders: " + TITLE], ["governor"], [TITLE]]
)
def test_report_flags_gaps_without_displaying_untrusted_diagnostics(errors):
    report = incomplete_report({"read_errors": errors})
    assert "| Equity | $1,500.00 |" in report
    if errors[0].startswith("resting"):
        assert "resting orders" in report.lower() and "resting_orders" not in report


@pytest.mark.parametrize("errors", [1, True, TITLE, {}, {"x": TITLE}, [None], [""]])
def test_invalid_error_metadata_cannot_certify_an_account(errors):
    report = incomplete_report({"read_errors": errors})
    assert "| Equity | unavailable" in report


@pytest.mark.parametrize("rows", [[], [None], [{}], [{"ticker": TITLE}], [{"ticker": "A"}] * 2])
def test_a_positive_mark_needs_distinct_identifiable_positions(rows):
    report = incomplete_report({"positions": rows})
    assert "| Open positions | 0 |" not in report
    assert "| Open positions | 2 |" not in report


@pytest.mark.parametrize(
    "gov",
    [
        TITLE,
        1,
        True,
        [TITLE],
        {"halted": False, "reasons": 1},
        {**_equity()["governor"], "reasons": [None]},
        {**_equity()["governor"], "reasons": ["SNAPSHOT_INCOMPLETE"]},
        {**_equity()["governor"], "reasons": [TITLE]},
    ],
)
def test_unusable_or_contradictory_governor_metadata_stays_private(gov):
    incomplete_report({"governor": gov})


def test_preserve_a_reported_stop_when_the_inventory_is_partial():
    gov = {**_equity()["governor"], "halted": True, "reasons": ["SNAPSHOT_INCOMPLETE"]}
    report = incomplete_report({"governor": gov, "read_errors": ["resting_orders"]})
    assert "| Governor halted | YES |" in report


@pytest.mark.parametrize("value", [TITLE, True, [TITLE], 1234])
def test_a_non_mapping_snapshot_is_unavailable(value):
    report = _render(equity=value)
    assert "snapshot unavailable" in report and CANARY not in report


@pytest.mark.parametrize(
    "bad", [{"count": 0}, {"count": True}, {"count": -1}, {"count": 0.001}, {"side": TITLE}]
)
def test_invalid_position_fields_cannot_support_a_precise_count(bad):
    report = incomplete_report({"positions": [{"ticker": "DEMO", **bad}]})
    assert "| Open positions | 1 |" not in report


def resting_row(**changes):
    return dict(
        {
            "ticker": "DEMO",
            "remaining": "0.25",
            "order_id": "sample",
            "no_price": "0.4995",
            "outcome_side": "no",
        },
        **changes,
    )


@pytest.mark.parametrize(
    "rows",
    [
        None,
        {},
        [TITLE],
        [{}],
        [resting_row()] * 2,
        [resting_row(remaining=None)],
        [resting_row(remaining="0")],
        [resting_row(order_id=TITLE)],
        [resting_row(ticker=TITLE)],
        [resting_row(no_price="1.0")],
        [resting_row(outcome_side=TITLE)],
    ],
)
def test_invalid_order_snapshot_cannot_support_a_clean_private_report(rows):
    report = incomplete_report({"resting_orders": rows})
    assert "| Open positions | 2 |" in report and "| Cash | $900.00 |" in report


@pytest.mark.parametrize("halted", [1, 0, None, "false", [], TITLE])
def test_an_explicit_unknown_halt_state_does_not_validate_the_report(halted):
    gov = {**_equity()["governor"], "halted": halted}
    report = incomplete_report({"governor": gov})
    assert "Governor halted | unknown" in report


def test_a_valid_fractional_snapshot_stays_private():
    result = _render(
        equity={
            **_equity(),
            "positions": [{"ticker": CANARY, "side": "NO", "count": 625.75}],
            "resting_orders": [resting_row(order_id=CANARY)],
        }
    )
    assert "Account review required" not in result
    assert "Equity change today" in result and CANARY not in result
