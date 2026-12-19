"""An independent, fictional account tape. No exchange, secrets or model."""
import json
from datetime import datetime, timedelta, timezone
from decimal import Context, Decimal, Inexact, ROUND_DOWN, localcontext

import pytest

from kalshi_toolbox.agent import activity
from kalshi_toolbox.agent.equity import ReviewError
from tests.test_equity_review import run


def line(kind, hour, **data):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    stamp = (start + timedelta(hours=hour)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return dict(type=kind, at=stamp, scope="fiction", **data)


def checkpoint(hour, cash, positions=None, events=0, flow=None):
    return line(
        "checkpoint",
        hour,
        cash=cash,
        positions=positions or {},
        events=events,
        verified=True,
        flow_after=flow,
        mark_policy="provided",
    )


def holding(count, mark):
    return dict(position_fp=count, mark_dollars=mark)


def fill(hour, ident, order, ticker, book, count, price, fee="0"):
    return line(
        "fill",
        hour,
        id=ident,
        order_id=order,
        ticker=ticker,
        book_side=book,
        count_fp=count,
        yes_price_dollars=price,
        fee_cost=fee,
    )


def encode(rows):
    return "".join(json.dumps(r) + "\n" for r in rows)


def tape():
    return [
        checkpoint(0, "20.00"),
        fill(1, "f1", "o1", "RED", "bid", "1.50", "0.4000", "0.01"),
        fill(1, "f2", "o1", "RED", "bid", "0.50", "0.4100", "0.005"),
        fill(2, "f3", "o2", "BLUE", "ask", "1.00", "0.5000", "0.01"),
        checkpoint(
            12,
            "18.67",
            {"RED": holding("2", "0.45"), "BLUE": holding("-1", "0.50")},
            3,
            {"id": "funds", "amount": "10"},
        ),
        fill(16, "f4", "o3", "RED", "ask", "0.50", "0.5600", "0.01"),
        line(
            "settlement",
            18,
            id="s1",
            ticker="RED",
            result="no",
            position_fp="1.50",
            revenue="0",
            fee_cost="0",
        ),
        line(
            "settlement",
            19,
            id="s2",
            ticker="BLUE",
            result="no",
            position_fp="-1",
            revenue="1",
            fee_cost="0",
        ),
        line("rebate", 20, id="r", amount="0.005"),
        line("fee", 21, id="c", amount="0.01"),
        line("adjustment", 22, id="a", amount="-0.02"),
        checkpoint(24, "29.915", events=6, flow={"id": "refund", "amount": "-5"}),
        checkpoint(36, "24.915"),
    ]


def test_replay_reconciles_fills_and_settlement_before_reporting_account_return():
    source = encode(tape())
    got = activity.review_jsonl(source)
    assert got["net_pnl_usd"] == "-0.085000"
    assert got["gross_contract_pnl_usd"] == "-0.025000"
    assert got["fees_usd"] == "0.045000"
    assert got["other_net_usd"] == "-0.020000" and got["rebates_usd"] == "0.005000"
    assert (got["fills"], got["settlements"], got["checkpoints"]) == (4, 2, 4)
    assert activity.review_jsonl(source) == got
    with localcontext(Context(prec=1, rounding=ROUND_DOWN)) as ctx:
        ctx.traps[Inexact] = True
        assert activity.review_jsonl(source) == got
        assert not ctx.flags[Inexact]


def test_balanced_cash_and_equal_marks_can_still_have_the_wrong_contract():
    rows = tape()
    held = rows[4]["positions"]
    held["UNKNOWN"] = held.pop("BLUE")
    with pytest.raises(ReviewError) as error:
        activity.review_jsonl(encode(rows))
    assert error.value.code == "inventory" and error.value.row == 5


@pytest.mark.parametrize(
    "prior,book,sold,expected,cash",
    [
        ("2.5", "ask", "3.50", "-1", "100.26"),
        ("-2.5", "bid", "3.50", "1", "101.24"),
        ("2.5", "ask", "2.5", "0", "100.90"),
        ("-2.5", "bid", "2.5", "0", "101.60"),
        ("0", "ask", "2.5", "-2.5", "98.40"),
        ("0", "bid", "2.5", "2.5", "99.10"),
    ],
)
def test_crossing_flat_prices_only_the_unmatched_quantity_on_the_new_side(
    prior, book, sold, expected, cash
):
    rows = [
        checkpoint(0, "100", {"T": holding(prior, "0.30")} if prior != "0" else {}),
        fill(1, "fill", "order", "T", book, sold, "0.3600"),
        checkpoint(12, cash, {"T": holding(expected, "0.52")} if expected != "0" else {}, 1),
    ]
    assert activity.review_jsonl(encode(rows))["fills"] == 1


@pytest.mark.parametrize(
    "n,edit,issue",
    [
        (1, {"id": "funds"}, "duplicate"),
        (2, {"id": "f1"}, "duplicate"),
        (3, {"order_id": "o1"}, "order"),
        (2, {"book_side": "ask"}, "order"),
        (0, {"verified": 1}, "verified"),
        (4, {"verified": False}, "verified"),
        (4, {"scope": "other"}, "scope"),
        (11, {"mark_policy": "other"}, "scope"),
        (4, {"events": True}, "coverage"),
        (4, {"events": 4}, "coverage"),
        (4, {"cash": "18.670001"}, "cash"),
        (4, {"positions": {}}, "inventory"),
        (4, {"positions": {"BLUE": holding("1", "0.5"), "RED": holding("2", "0.45")}}, "inventory"),
        (4, {"positions": {"BLUE": holding("0", "0.5")}}, "inventory"),
        (6, {"result": "yes"}, "settlement"),
        (6, {"result": "scalar"}, "settlement"),
        (6, {"ticker": "MISSING"}, "settlement"),
        (6, {"revenue": "0.000001"}, "settlement"),
        (6, {"position_fp": "-1.5"}, "settlement"),
        (7, {"ticker": "RED"}, "settlement"),
        (9, {"amount": "-1"}, "money"),
        (9, {"amount": "0"}, "money"),
        (2, {"at": "2025-12-31T23:59:59Z"}, "sequence"),
        (2, {"at": "2026-01-01T01:00:00"}, "sequence"),
        (12, {"at": "2026-01-04T00:00:00Z"}, "time"),
        (12, {"flow_after": {"id": "last", "amount": "3"}}, "closing"),
        (1, {"fee_cost": "50"}, "negative"),
        (1, {"fee_cost": "0.0000001"}, "ledger_schema"),
        (1, {"yes_price_dollars": "1"}, "ledger_schema"),
        (1, {"count_fp": "0.001"}, "ledger_schema"),
        (1, {"count_fp": 1.50}, "ledger_schema"),
        (1, {"ticker": " "}, "ledger_schema"),
        (1, {"price": "0.5"}, "ledger_schema"),
        (1, {"book_side": "ask "}, "ledger_schema"),
        (1, {"yes_price_dollars": "0.40001"}, "ledger_schema"),
        (1, {"subaccount_number": 1}, "ledger_schema"),
        (1, {"order_id": "../secret"}, "ledger_schema"),
        (4, {"flow_after": {"id": "x", "amount": 1}}, "ledger_schema"),
    ],
)
def test_changing_one_fact_withholds_every_total(n, edit, issue):
    rows = tape()
    rows[n].update(edit)
    with pytest.raises(ReviewError) as error:
        activity.review_jsonl(encode(rows))
    assert error.value.code == issue
    if not (n == 1 and edit == {"id": "funds"}):
        assert error.value.row == n + 1


@pytest.mark.parametrize(
    "breakage", ["empty", "first", "last", "reopen", "zero", "extra", "bad link"]
)
def test_unclosed_or_contradictory_activity_is_never_a_partial_result(breakage):
    rows = tape()
    if breakage == "empty":
        rows.clear()
    elif breakage == "first":
        rows.pop(0)
    elif breakage == "last":
        rows = rows[:-2]
    elif breakage == "reopen":
        rows.insert(-1, fill(26, "extra", "again", "RED", "bid", "1", "0.01"))
    elif breakage == "zero":
        rows[0]["cash"] = "0"
    elif breakage == "extra":
        rows[-1]["positions"] = {"A": holding("1", "0")}
    else:
        rows[4]["flow_after"]["id"] = "f1"
    with pytest.raises(ReviewError):
        activity.review_jsonl(encode(rows))


def month(year, number, held="X", side="2", mark="0.50", cash="10"):
    import calendar

    start = datetime(year, number, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(calendar.monthrange(year, number)[1] + 1):
        row = checkpoint(0, cash, {held: holding(side, mark)} if held else {})
        row["at"] = (start + timedelta(days=i)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows.append(row)
    return rows


@pytest.mark.parametrize("shift", ["none", "ticker", "count", "zero", "account", "marks", "policy"])
def test_month_boundary_compares_each_contract(tmp_path, shift):
    before = month(2028, 2)
    now = month(2028, 3)
    if shift == "ticker":
        now = month(2028, 3, held="Y")
    elif shift == "count":
        now = month(2028, 3, side="1", mark="1.00")
    elif shift == "zero":
        now = month(2028, 3, held=None, cash="11")
    elif shift == "account":
        for row in now:
            row.update(scope="different")
    elif shift == "marks":
        now = month(2028, 3, mark="0.51")
    elif shift == "policy":
        for row in now:
            row.update(mark_policy="new")
    prior = tmp_path / "earlier"
    current = tmp_path / "current"
    prior.write_text(encode(before))
    current.write_text(encode(now))
    if shift == "none":
        metrics = activity.review_file(current, month="2028-03", previous=prior)
        assert metrics["opening_equity_usd"] == "11.000000"
    else:
        with pytest.raises(ReviewError) as error:
            activity.review_file(current, month="2028-03", previous=prior)
        assert error.value.code == "ledger_link"


def test_cli_ledger_is_private_and_bad_rows_only_report_a_code(tmp_path, capsys):
    rows = tape()
    path = tmp_path / "KEEP-PRIVATE"
    path.write_text(encode(rows))
    run("--ledger", str(path), "--json")
    assert json.loads(capsys.readouterr().out) == {
        "status": "activity_checked",
        "source": "local",
        "coverage_verified": False,
    }
    run("--ledger", str(path), "--json", "--local-totals")
    assert json.loads(capsys.readouterr().out)["metrics"] == activity.review_jsonl(encode(rows))
    rows[4]["positions"]["KEEP-PRIVATE"] = rows[4]["positions"].pop("BLUE")
    path.write_text(encode(rows))
    before = path.read_bytes()
    with pytest.raises(SystemExit) as exit:
        run("--ledger", str(path), "--json", "--local-totals")
    assert exit.value.code == 1
    output, errors = capsys.readouterr()
    assert not errors and "KEEP-PRIVATE" not in output and "metrics" not in output
    assert json.loads(output) == dict(status="review", source="local", row=5, issue="inventory")
    assert before == path.read_bytes() and list(tmp_path.iterdir()) == [path]


def test_cli_fictional_ledger_runs_through_the_file_parser(tmp_path, capsys):
    run("--example-ledger")
    template = capsys.readouterr().out
    expected = activity.review_jsonl(template)
    assert expected["net_pnl_usd"] == "-0.085000"
    run("--demo-ledger", "--json")
    result = json.loads(capsys.readouterr().out)
    assert result == dict(
        status="activity_checked", source="fictional", coverage_verified=False, metrics=expected
    )
    run("--demo-ledger")
    output = capsys.readouterr().out
    assert "Fictional" in output and "-$0.085" in output and "4 fills" in output


def test_ledger_real_cli_needs_no_site_packages_or_credentials(tmp_path):
    from tests.offline_cli import offline_cli

    (tmp_path / ".env").write_text("NOT_A_REAL_KEY=invalid")
    template = offline_cli(tmp_path, "equity", "--example-ledger")
    path = tmp_path / "KEEP-PRIVATE.jsonl"
    path.write_text(template.replace("RED", "DO-NOT-PRINT"))
    data = offline_cli(tmp_path, "equity", "--ledger", str(path), "--json")
    assert json.loads(data) == dict(
        source="local", status="activity_checked", coverage_verified=False
    )
    assert all(
        secret not in data for secret in ("KEEP-PRIVATE", str(path), "DO-NOT-PRINT", "24.915")
    )
    demo = offline_cli(tmp_path, "equity", "--demo-ledger")
    assert "-$0.085" in demo
    path.write_text(path.read_text().replace('"fee_cost":"0.01"', '"fee_cost":"0.02"', 1))
    refused = offline_cli(
        tmp_path, "equity", "--ledger", str(path), "--json", "--local-totals", code=1
    )
    assert json.loads(refused) == dict(source="local", status="review", row=5, issue="cash")


@pytest.mark.parametrize(
    "variant",
    ["link", "hard", "dir", "malformed", "huge", "nested", "duplicate", "bad-utf8", "fifo"],
)
def test_unsafe_ledger_files_never_expose_a_partial_result(tmp_path, capsys, variant, monkeypatch):
    import os

    path = tmp_path / "NEVER-PRINT"
    original = tmp_path / "original"
    content = encode(tape())
    original.write_text(content)
    if variant == "link":
        path.symlink_to(original)
    elif variant == "hard":
        path.hardlink_to(original)
    elif variant == "dir":
        path.mkdir()
    elif variant == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("No named pipes")
        os.mkfifo(path)
    elif variant == "malformed":
        path.write_text(content + '{"broken":NaN}')
    elif variant == "huge":
        path.write_text(content)
        monkeypatch.setattr(activity, "_LIMIT", 100)
    elif variant == "nested":
        path.write_text(content + "[" * 2000 + "]" * 2000)
    elif variant == "duplicate":
        path.write_text(
            content.replace('"position_fp": "2"', '"position_fp": "2","position_fp":"2"', 1)
        )
    else:
        path.write_bytes(b"\xff\xfe")
    with pytest.raises(SystemExit) as refusal:
        run("--ledger", str(path), "--local-totals", "--json")
    assert refusal.value.code == 1
    output, errors = capsys.readouterr()
    assert not errors and "NEVER-PRINT" not in output and "metrics" not in output
    assert json.loads(output)["status"] == "review"


def test_many_crossings_match_independent_collateral_identities():
    from fractions import Fraction
    import random

    rng = random.Random(4457)
    cash = Fraction(10000)
    inventory = {"A": Fraction(0), "B": Fraction(0)}
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def show(value):
        return format(Decimal(value.numerator) / Decimal(value.denominator), "f")

    rows = [checkpoint(0, "10000")]
    for i in range(1, 301):
        ticker = rng.choice(("A", "B"))
        before = inventory[ticker]
        signed = rng.choice((-1, 1)) * Fraction(rng.randrange(1, 2000), 100)
        price = Fraction(rng.randrange(1, 10000), 10000)
        fee = Fraction(rng.randrange(0, 500), 1000000)
        after = inventory[ticker] = before + signed
        cash += min(after, 0) - min(before, 0) - signed * price - fee
        event = fill(
            1,
            f"f{i}",
            f"o{i}",
            ticker,
            "bid" if signed > 0 else "ask",
            show(abs(signed)),
            show(price),
            show(fee),
        )
        event["at"] = (start + timedelta(minutes=i * 2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows.append(event)
        held = {key: holding(show(count), "0.5501") for key, count in inventory.items() if count}
        snapshot = checkpoint(1, show(cash), held, 1)
        snapshot["at"] = (start + timedelta(minutes=i * 2 + 1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows.append(snapshot)
    metrics = activity.review_jsonl(encode(rows))
    marked = sum(abs(q) * Fraction(5501, 10000) for q in inventory.values())
    assert metrics["fills"] == 300
    assert Fraction(metrics["net_pnl_usd"]) == cash + marked - 10000


@pytest.mark.parametrize(
    "breakage", ["event id", "order direction", "order market", "post settlement", "distinct"]
)
def test_cross_month_identity_and_finality_even_when_balances_tie(tmp_path, breakage):
    jan = month(2026, 1, held=None)
    feb = month(2026, 2, held=None)
    for i, rows in enumerate([jan, feb]):
        market = "A" if not i or breakage == "post settlement" else "B"
        order = "order" if not i or breakage in ("order direction", "order market") else "new"
        is_bid = not i or breakage != "order direction"
        opened = fill(
            1,
            "a" if not i or breakage == "event id" else "c",
            order,
            market,
            "bid" if is_bid else "ask",
            "1.00",
            "0.50",
        )
        closed = line(
            "settlement",
            2,
            id="b" if not i else "d",
            ticker=market,
            result="yes" if is_bid else "no",
            position_fp="1" if is_bid else "-1",
            revenue="1",
            fee_cost="0.50",
        )
        for r in (opened, closed):
            r["at"] = rows[0]["at"][:10] + r["at"][10:]
        rows[1]["events"] = 2
        rows[1:1] = [opened, closed]
    current, earlier = tmp_path / "feb", tmp_path / "jan"
    earlier.write_text(encode(jan))
    current.write_text(encode(feb))
    assert activity.review_file(current, month="2026-02")["net_pnl_usd"] == "0.000000"
    if breakage == "distinct":
        assert activity.review_file(current, month="2026-02", previous=earlier)["fills"] == 1
    else:
        with pytest.raises(ReviewError) as issue:
            activity.review_file(current, month="2026-02", previous=earlier)
        assert issue.value.code == "ledger_link"


@pytest.mark.parametrize(
    "options",
    [
        ["--demo-ledger", "--month", "2026-01"],
        ["--example-ledger", "--previous-file", "private"],
        ["--ledger", "missing", "--previous-file", "also-missing"],
        ["--ledger", "missing", "--month", "2026-01"],
    ],
)
def test_invalid_source_and_period_combinations_never_print_a_report(capsys, options):
    with pytest.raises(SystemExit) as exit:
        run(*options, "--json", "--local-totals")
    output, errors = capsys.readouterr()
    assert exit.value.code == 1 and not errors
    data = json.loads(output)
    assert data["status"] == "review" and "metrics" not in data
    assert "private" not in output and "missing" not in output
