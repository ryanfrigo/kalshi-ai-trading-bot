"""UTC calendar boundaries, continuity checks and privacy use invented statements only."""
import calendar
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from kalshi_toolbox.agent.equity import HEADER, ReviewError, review_csv, review_file
from tests.test_equity_review import run


def month_csv(year=2028, month=2, events=None, cash=120, marked=30):
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    rows = [HEADER]
    for d in range(calendar.monthrange(year, month)[1] + 1):
        stamp = (start + timedelta(days=d)).strftime("%Y-%m-%dT%H:%M:%SZ")
        flow, contracts, fees, rebates, other, mark_change = (events or {}).get(d, [0] * 6)
        cash += contracts - fees + rebates + other
        marked += mark_change
        rows.append(f"{stamp},{cash},{marked},{flow},{contracts},{fees},{rebates},{other},yes")
        cash += flow
    return "\n".join(rows) + "\n"


@pytest.mark.parametrize(
    "year,month,n", [(2028, 2, 30), (2029, 2, 29), (2030, 4, 31), (2030, 12, 32)]
)
def test_all_month_lengths_and_utc_rollover(year, month, n):
    result = review_csv(month_csv(year, month), month=f"{year:04d}-{month:02d}")
    assert result["checkpoints"] == n and Decimal(result["time_weighted_return_pct"]) == 0
    assert result["opening_equity_usd"] == result["closing_equity_usd"] == "150.000000"


def test_current_month_stays_under_review_while_reading_the_previous_one(tmp_path, monkeypatch):
    from kalshi_toolbox.agent import equity

    current = tmp_path / "feb.csv"
    prior = tmp_path / "jan.csv"
    current.write_text(month_csv())
    prior.write_text(month_csv(month=1))
    original = equity.review_csv

    def change_during_previous(data, *, month):
        if month == "2028-01":
            current.write_text("corrected after review")
        return original(data, month=month)

    monkeypatch.setattr(equity, "review_csv", change_during_previous)
    with pytest.raises(ReviewError) as problem:
        review_file(current, month="2028-02", previous=prior)
    assert problem.value.code == "input"


@pytest.mark.parametrize(
    "target",
    ["", "2028-2", "2028-00", "2028-13", "0000-01", "9999-12", "2027-02", "２０２８-０２", "file", 3],
)
def test_a_partial_or_invalid_period_cannot_be_called_a_month(target):
    with pytest.raises(ReviewError) as issue:
        review_csv(month_csv(), month=target)
    assert issue.value.code == "month"


def test_late_opening_and_early_close_fail_even_when_all_gaps_are_less_than_a_day():
    source = month_csv()
    for shifted in (
        source.replace("2028-02-01T00:00:00Z", "2028-02-01T00:00:01Z"),
        source.replace("2028-03-01T00:00:00Z", "2028-02-29T23:59:59Z"),
    ):
        assert review_csv(shifted)["checkpoints"] == 30
        with pytest.raises(ReviewError) as exc:
            review_csv(shifted, month="2028-02")
        assert exc.value.code == "month"


def test_failed_deposit_adjustment_cannot_make_a_loss_look_profitable():
    source = month_csv(
        events={
            3: (200, -20, 1, 0, 0, 20),  # new open marks and a deposit after this observation
            5: (-60, 4, 2, 1, -1, -20),
        }
    )
    result = review_csv(source, month="2028-02")
    assert result["deposits_usd"] == "200.000000"
    assert result["withdrawals_usd"] == "60.000000"
    assert result["opening_equity_usd"] == "150.000000"
    assert result["closing_equity_usd"] == "271.000000"
    assert result["net_pnl_usd"] == "-19.000000"
    assert Decimal(result["time_weighted_return_pct"]) < 0
    assert Decimal(result["max_observed_drawdown_pct"]) > 0


def test_continuity_compares_cash_and_marks_even_if_total_equity_matches(tmp_path, capsys):
    path, prior = tmp_path / "PRIVATE.csv", tmp_path / "PRIVATE-earlier.csv"
    prior.write_text(month_csv(2029, 12))
    path.write_text(month_csv(2030, 1))
    args = ["--file", str(path), "--month", "2030-01", "--previous-file", str(prior), "--json"]
    run(*args)
    data = json.loads(capsys.readouterr().out)
    assert data == {
        "source": "local",
        "status": "arithmetic_checked",
        "scope": "utc_month",
        "previous_link_checked": True,
    }
    run(*args, "--local-totals")
    assert json.loads(capsys.readouterr().out)["metrics"]["closing_marks_usd"] == "30.000000"
    for earlier, code in (
        (month_csv(2029, 12, cash=121, marked=29), "continuity"),
        (month_csv(2029, 10), "previous"),
        ("PRIVATE invalid prior", "previous"),
    ):
        prior.write_text(earlier)
        with pytest.raises(SystemExit) as exc:
            run(*args, "--local-totals")
        assert exc.value.code == 1
        received = capsys.readouterr()
        assert not received.err and "PRIVATE" not in received.out and "2030" not in received.out
        result = json.loads(received.out)
        assert "metrics" not in result and result["issue"] == code


def test_prior_month_needs_an_explicit_target_and_private_inputs_are_not_demo_flags(
    tmp_path, capsys
):
    ledger = tmp_path / "PRIVATE"
    ledger.write_text(month_csv())
    for flags in (
        ["--demo", "--month", "2028-02"],
        ["--example-csv", "--previous-file", str(ledger)],
        ["--file", str(ledger), "--previous-file", str(ledger)],
    ):
        with pytest.raises(SystemExit) as exc:
            run(*flags, "--json")
        assert exc.value.code == 1
        received = capsys.readouterr()
        assert "PRIVATE" not in received.out and HEADER not in received.out
        assert json.loads(received.out)["issue"] == "month_options"


def test_a_link_or_invalid_source_never_releases_totals(tmp_path):
    source = tmp_path / "PRIVATE.csv"
    source.write_text(month_csv())
    link = tmp_path / "link"
    link.symlink_to(source)
    with pytest.raises(ReviewError, match="CSV"):
        review_file(link, month="2028-02")
