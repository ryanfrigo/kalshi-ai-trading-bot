"""Checks for a supplied run of complete fictional monthly ledgers."""
import json
from decimal import Context, Inexact, localcontext

import pytest

from kalshi_toolbox.agent import activity
from kalshi_toolbox.agent.equity import ReviewError
from tests.test_activity_replay import encode, fill, line, month


def save(root, rows):
    path = root / (rows[0]["at"][:7] + ".jsonl")
    path.write_text(encode(rows))
    return path


def quarter(root, **kwargs):
    return activity.review_months(root, start="2028-01", end="2028-03", **kwargs)


def same_balance(root, fault):
    for i in (1, 2, 3):
        cash = "10" if i == 1 else "10.50"
        rows = month(2028, i, held=None, cash=cash)
        if i == 2:
            save(root, rows)
            continue
        first = i == 1
        market = "A" if first or fault == "final" else "B"
        order = "o-1" if first or fault == "order" else "o-2"
        ident = "fill-1" if first or fault == "reused" else "fill-2"
        entry = fill(1, ident, order, market, "bid", "1.00", "0.50")
        final = line(
            "settlement",
            2,
            id=f"set-{i}",
            ticker=market,
            result="yes",
            position_fp="1",
            revenue="1",
            fee_cost="0",
        )
        for event in (entry, final):
            event["at"] = rows[0]["at"][:10] + event["at"][10:]
        for row in rows[1:]:
            row["cash"] = "10.50" if first else "11"
        rows[1]["events"] = 2
        rows[1:1] = [entry, final]
        save(root, rows)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("reused", "duplicate"),
        ("final", "settlement"),
        ("order", "order"),
        ("clean", None),
    ],
)
def test_a_quiet_month_cannot_hide_a_conflict(tmp_path, fault, reason):
    same_balance(tmp_path, fault)
    a, b, c = sorted(tmp_path.iterdir())
    # Both existing adjacent-month checks pass, even with the planted conflict.
    assert activity.review_file(b, month="2028-02", previous=a)["fills"] == 0
    assert activity.review_file(c, month="2028-03", previous=b)["fills"] == 1
    if reason:
        with pytest.raises(ReviewError) as withheld:
            quarter(tmp_path)
        assert withheld.value.code == reason
        return
    report = quarter(tmp_path)
    assert list(report["months"]) == ["2028-01", "2028-02", "2028-03"]
    assert report["totals"]["fills"] == report["totals"]["settlements"] == 2
    assert report["totals"]["net_pnl_usd"] == "1.000000"
    assert report["totals"]["checkpoints"] == 92
    assert "fill-1" not in json.dumps(report)


def flows(root):
    for i, opening, changes in [
        (1, "100", [("rebate", "25", "125", None), ("fee", "5", "120", "60")]),
        (2, "180", [("fee", "45", "135", "-15")]),
        (3, "120", [("rebate", "12", "132", None)]),
    ]:
        rows = month(2028, i, held=None, cash=opening)
        events = []
        for day, (kind, amount, cash, transfer) in enumerate(changes, 1):
            ident = f"item-{i}-{day}"
            r = line(kind, 1, id=ident, amount=amount)
            r["at"] = rows[day - 1]["at"][:10] + r["at"][10:]
            events.append((day, r))
            rows[day].update(cash=cash, events=1)
            if transfer:
                rows[day]["flow_after"] = dict(amount=transfer, id=f"move-{i}")
            for row in rows[day + 1 :]:
                row["cash"] = str(int(cash) + int(transfer or 0))
        for day, r in reversed(events):
            rows.insert(day, r)
        save(root, rows)


def test_exact_linking_keeps_a_peak_across_months_and_excludes_cash_flows(tmp_path):
    flows(tmp_path)
    with localcontext(Context(prec=3, traps=[Inexact])):
        report = quarter(tmp_path)
    # Unit prices 1 -> 1.25 -> 1.20 -> .90 -> .99. A monthly reset hides 3 points.
    totals = report["totals"]
    assert [m["time_weighted_return_pct"] for m in report["months"].values()] == [
        "20.000000",
        "-25.000000",
        "10.000000",
    ]
    assert totals["time_weighted_return_pct"] == "-1.000000"
    assert totals["max_observed_drawdown_pct"] == "28.000000"
    assert totals["net_pnl_usd"] == "-13.000000"
    assert totals["deposits_usd"] == "60.000000"
    assert totals["withdrawals_usd"] == "15.000000"
    assert totals["fees_usd"] == "50.000000"
    assert totals["rebates_usd"] == "37.000000"
    assert totals["closing_equity_usd"] == "132.000000"
    assert totals["opening_equity_usd"] == "100.000000"


@pytest.mark.parametrize(
    "change", ["scope", "policy", "cash", "inventory", "mark", "middle", "tail", "date"]
)
def test_no_partial_results_if_any_month_fails(tmp_path, change):
    for i in (1, 2, 3):
        if (i == 2 and change == "middle") or (i == 3 and change == "tail"):
            continue
        rows = month(2028, i)
        if i == 3:
            if change == "scope":
                for row in rows:
                    row["scope"] = "other"
            elif change == "policy":
                for row in rows:
                    row["mark_policy"] = "other"
            elif change == "cash":
                rows = month(2028, i, cash="11")
            elif change == "inventory":
                rows = month(2028, i, held="other")
            elif change == "mark":
                rows = month(2028, i, mark="0.4750")
            elif change == "date":
                rows.pop()
        save(tmp_path, rows)
    with pytest.raises(ReviewError):
        quarter(tmp_path)


def test_changing_the_first_copy_during_the_last_review_fails(tmp_path, monkeypatch):
    flows(tmp_path)
    first, _, _ = sorted(tmp_path.iterdir())
    prior = activity._review

    def review(text, period, *args, **kwargs):
        if period == "2028-03":
            first.write_text("private")
        return prior(text, period, *args, **kwargs)

    monkeypatch.setattr(activity, "_review", review)
    with pytest.raises(ReviewError) as withheld:
        quarter(tmp_path)
    assert "private" not in str(withheld.value)
    assert withheld.value.code == "ledger_input"


@pytest.mark.parametrize(
    "start,end",
    [
        ("2028-01", "2027-12"),
        ("2028-13", "2029-03"),
        ("../secret", "2030-01"),
        ("2001-01", "9999-12"),
        ("0000-01", "0000-12"),
        ("2001-01", None),
    ],
)
def test_range_checked_before_reading(tmp_path, start, end, monkeypatch):
    monkeypatch.setattr(activity, "_read", lambda *a: pytest.fail("opened a file"))
    with pytest.raises(ReviewError):
        activity.review_months(tmp_path, start=start, end=end)


def test_december_rollover_and_single_month(tmp_path):
    for year, index in ((2027, 12), (2028, 1), (2028, 2)):
        save(tmp_path, month(year, index))
    result = activity.review_months(tmp_path, start="2027-12", end="2028-02")
    assert result["totals"]["checkpoints"] == 92
    feb = activity.review_months(tmp_path, start="2028-02", end="2028-02")
    assert feb["totals"] == feb["months"]["2028-02"]


@pytest.mark.parametrize("issue", ["directory", "link", "hardlink", "changed", "alias", "oversize"])
def test_require_a_stable_set_of_independent_files(tmp_path, monkeypatch, issue):
    root = tmp_path / "actual"
    root.mkdir()
    flows(root)
    a, b, c = sorted(root.iterdir())
    if issue == "directory":
        alias = tmp_path / "alias"
        alias.symlink_to(root, target_is_directory=True)
        root = alias
    elif issue == "link":
        target = b.rename(tmp_path / "alias")
        b.symlink_to(target)
    elif issue == "hardlink":
        (tmp_path / "alias").hardlink_to(b)
    elif issue in ("changed", "alias"):
        prior = activity._review
        replacement = tmp_path / "replacement"
        replacement.write_bytes(a.read_bytes())

        def tamper(text, period, *args, **kwargs):
            if period == "2028-03":
                if issue == "changed":
                    replacement.replace(a)
                else:
                    (tmp_path / "alias").hardlink_to(a)
            return prior(text, period, *args, **kwargs)

        monkeypatch.setattr(activity, "_review", tamper)
    else:
        monkeypatch.setattr(activity, "_LIMIT", sum(p.stat().st_size for p in (a, b, c)) - 1)
    with pytest.raises(ReviewError) as withheld:
        quarter(root)
    assert withheld.value.code == ("ledger_range" if issue == "oversize" else "ledger_input")


def test_identical_order_terms_can_have_later_partial_fills_without_reused_activity(tmp_path):
    for number in [1, 2, 3]:
        rows = month(2028, number, held=None)
        if number != 2:
            events = [
                fill(1, f"in-{number}", "open", "A", "bid", "0.50", "0.45"),
                fill(2, f"out-{number}", f"close-{number}", "A", "ask", "0.50", "0.45"),
            ]
            for event in events:
                event["at"] = rows[0]["at"][:10] + event["at"][10:]
            rows[1]["events"] = 2
            rows[1:1] = events
        save(tmp_path, rows)
    result = quarter(tmp_path)
    assert result["totals"]["fills"] == 4
    assert result["totals"]["net_pnl_usd"] == "0.000000"


def test_cannot_reuse_a_cash_flow_id_as_a_later_fee(tmp_path):
    flows(tmp_path)
    later = tmp_path / "2028-03.jsonl"
    later.write_text(later.read_text().replace("item-3-1", "move-1"))
    with pytest.raises(ReviewError) as withheld:
        quarter(tmp_path)
    assert withheld.value.code == "duplicate"


def test_scope_is_the_selected_range_not_an_inferred_account_history(tmp_path):
    flows(tmp_path)
    before = {}
    for p in tmp_path.iterdir():
        before[p.name] = p.read_bytes()
    (tmp_path / "unrelated.jsonl").write_text("not part of this review")
    result = quarter(tmp_path)
    assert len(result["months"]) == 3
    assert before == {name: (tmp_path / name).read_bytes() for name in before}
    assert len(list(tmp_path.iterdir())) == 4
