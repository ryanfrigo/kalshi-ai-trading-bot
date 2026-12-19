"""Only synthetic input. The accounting CLI never needs an account or a model."""

import json
import random
from datetime import datetime, timedelta, timezone
from decimal import Context, Decimal, Inexact, ROUND_UP, localcontext
from fractions import Fraction

import pytest

from kalshi_toolbox.agent.equity import DEMO, HEADER, ReviewError, review_csv, review_file
from kalshi_toolbox.cli import build_parser


def run(*params):
    args = build_parser().parse_args(["equity", *params])
    args.func(args)


def test_unchanged_cash_plus_marks_can_hide_losses():
    assert review_csv(DEMO) == {
        "checkpoints": 4,
        "gross_contract_pnl_usd": "-8.000000",
        "fees_usd": "2.100000",
        "rebates_usd": "0.050000",
        "other_net_usd": "0.050000",
        "net_pnl_usd": "-10.000000",
        "time_weighted_return_pct": "-1.000000",
        "max_observed_drawdown_pct": "10.000000",
    }


def rows(*entries):
    return (
        HEADER
        + "\n"
        + "".join(
            f"2026-02-{i:02d}T00:00:00Z,{values},yes\n" for i, values in enumerate(entries, 1)
        )
    )


def test_non_trading_flows_are_neutral_even_with_nonzero_initial_mark():
    s = rows("5,20,0,0,0,0,0", "5,20,1000,0,0,0,0", "1005,20,-1005,0,0,0,0", "0,20,0,0,0,0,0")
    m = review_csv(s)
    for key in ("time_weighted_return_pct", "max_observed_drawdown_pct", "net_pnl_usd"):
        assert Decimal(m[key]) == 0


def test_subcent_fees_and_changing_marks():
    s = rows("1,2,0,0,0,0,0", "0.999998,2.5,0,0,0.000004,0.000003,-0.000001")
    with localcontext() as ctx:
        ctx.prec = 4
        m = review_csv(s)
    assert m["net_pnl_usd"] == "0.499998"
    assert m["time_weighted_return_pct"] == "16.666600"
    with pytest.raises(ReviewError, match="Cash differs"):
        review_csv(s.replace("0.999998", "0.999999"))


def test_terminal_loss_is_visible_and_cannot_be_restarted_by_a_deposit():
    start = "0,200,0,0,0,0,0"
    result = review_csv(rows(start, "0,0,0,0,0,0,0"))
    assert Decimal(result["time_weighted_return_pct"]) == -100
    assert Decimal(result["max_observed_drawdown_pct"]) == 100
    with pytest.raises(ReviewError, match="equity first reaches zero"):
        review_csv(rows(start, "0,0,50,0,0,0,0", "50,0,0,0,0,0,0"))


def test_returns_match_independent_fraction_calculation():
    rng = random.Random(7752)
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    cash, mark, flow = 10000, 100, 0
    entries = [HEADER, "2026-01-01T00:00:00Z,10000,100,0,0,0,0,0,yes"]
    nav = peak = Fraction(1)
    drawdown = Fraction(0)
    for i in range(1, 181):
        now += timedelta(hours=rng.randint(2, 24))
        base = cash + mark + flow
        activity = rng.randint(-90, 90)
        cash += flow + activity - 2
        mark = rng.randint(10, 300)
        flow = rng.randint(-200, 200) if i < 180 else 0
        nav *= Fraction(cash + mark, base)
        peak = max(peak, nav)
        drawdown = max(drawdown, 1 - nav / peak)
        entries.append(f"{now:%Y-%m-%dT%H:%M:%SZ},{cash},{mark},{flow},{activity},4,1,1,yes")
    result = review_csv("\n".join(entries))
    assert float(result["time_weighted_return_pct"]) == pytest.approx(
        float((nav - 1) * 100), abs=5e-7
    )
    assert float(result["max_observed_drawdown_pct"]) == pytest.approx(
        float(drawdown * 100), abs=5e-7
    )


@pytest.mark.parametrize(
    "before,after,code",
    [
        ("cash,", "account_id,", "schema"),
        ("2026-01-02T12", "2026-01-02T00", "time"),
        ("2026-01-02T12", "2026-01-01T23", "time"),
        ("2026-01-03T00", "2026-01-04T00", "time"),
        ("2026-01-02", "2026-13-02", "time"),
        ("00:00Z", "00:00+07:00", "time"),
        ("T12:00:00Z", "T12:00:00", "time"),
        ("100,0,0,0", "100,0,1,0", "opening"),
        ("100,0,0,0", "100,0,0,1", "opening"),
        ("100,0,0,0", "0,0,0,0", "opening"),
        ("60,40,0,-40", "60,40,1,-40", "closing"),
        ("180,0,-80", "180,0,-181", "negative"),
        ("60,40", "60,-1", "negative"),
        ("31,1,0", "31,-1,0", "negative"),
        ("31,1,0", "31,1,-1", "negative"),
        ("31,1,0", "31,1,0,0", "schema"),
        ("60,50,90", "61,50,90", "cash"),
        ("60,50,90", "60,50,89", "cash"),
        ("60,40,0", "59.999999,40,0", "cash"),
        ("0.05,yes", "0.05,no", "verified"),
        ("0.05,yes", "0.05,", "verified"),
    ],
)
def test_incomplete_ledger_never_returns_a_partial_result(before, after, code):
    with pytest.raises(ReviewError) as e:
        review_csv(DEMO.replace(before, after, 1))
    assert e.value.code == code


@pytest.mark.parametrize("value", ["nan", "inf", " 0", "10%", "1e3", "", "١", "0.0000001", "=5"])
def test_money_fields_are_decimal_usd_only(value):
    with pytest.raises(ReviewError) as e:
        review_csv(DEMO.replace("60,50", f"{value},50"))
    assert e.value.code == "money"


@pytest.mark.parametrize(
    "s", ["", HEADER, HEADER + '\n"a', DEMO + "\n", "\n".join(DEMO.splitlines()[:2])]
)
def test_empty_or_incomplete_file(s):
    with pytest.raises(ReviewError):
        review_csv(s)


def test_file_limits_and_bom(tmp_path, monkeypatch):
    path = tmp_path / "book.equity.csv"
    path.write_bytes(b"\xff\xff")
    with pytest.raises(ReviewError):
        review_file(path)
    path.write_bytes(DEMO.replace("\n", "\r\n").encode("utf-8-sig"))
    assert review_file(path) == review_csv(DEMO)
    monkeypatch.setattr("kalshi_toolbox.agent.equity._MAX_BYTES", 12)
    with pytest.raises(ReviewError):
        review_file(path)
    with pytest.raises(ReviewError):
        review_file(tmp_path)


def test_account_return_and_cli_totals_do_not_inherit_callers_decimal_settings(tmp_path, capsys):
    data = HEADER + (
        "\n2026-01-01T00:00:00Z,90,0,0,0,0,0,0,yes"
        "\n2026-01-02T00:00:00Z,77.654321,0,0,-12.345678,0.000001,0,0,yes\n"
    )
    path = tmp_path / "account.csv"
    path.write_text(data)
    baseline = review_csv(data)
    with localcontext(Context(prec=1, rounding=ROUND_UP)) as ctx:
        ctx.traps[Inexact] = True
        assert review_csv(data) == baseline
        run("--file", str(path), "--local-totals")
        assert not ctx.flags[Inexact]
    output = capsys.readouterr().out
    assert "-$12.345679" in output and "$0.000001" in output


@pytest.mark.parametrize("change", ["rewrite", "replace", "remove", "link"])
def test_a_changing_file_never_releases_earlier_totals(tmp_path, monkeypatch, capsys, change):
    from kalshi_toolbox.agent import equity

    path = tmp_path / "sensitive.csv"
    path.write_text(DEMO)
    other = tmp_path / "other"
    original = equity.review_csv

    def changing(*args, **kwargs):
        result = original(*args, **kwargs)
        if change == "rewrite":
            path.write_text("changed")
        elif change == "replace":
            other.write_text(DEMO)
            other.replace(path)
        elif change == "link":
            other.hardlink_to(path)
        else:
            path.unlink()
        return result

    monkeypatch.setattr(equity, "review_csv", changing)
    with pytest.raises(SystemExit) as error:
        run("--file", str(path), "--local-totals", "--json")
    assert error.value.code == 1
    output, errors = capsys.readouterr()
    assert not errors and "sensitive" not in output and "metrics" not in output
    assert json.loads(output)["issue"] == "input"


def test_cli_requires_one_explicit_input(capsys):
    for params in [(), ("--file", "a", "--demo"), ("--file", "a", "--local")]:
        with pytest.raises(SystemExit) as e:
            run(*params)
        assert e.value.code == 2


def test_demo_and_export_match(capsys):
    run("--example-csv")
    assert capsys.readouterr().out == DEMO
    run("--demo", "--json")
    result = json.loads(capsys.readouterr().out)
    assert result["source"] == "fictional"
    assert result["metrics"] == review_csv(DEMO)
    run("--demo")
    out = capsys.readouterr().out
    assert "-$10.00" in out and "-1.000000%" in out and "10.000000%" in out
    assert "Fictional" in out


def test_file_hides_metrics_by_default_and_does_not_write(tmp_path, capsys):
    path = tmp_path / "private-example.equity.csv"
    path.write_text(DEMO)
    run("--file", str(path), "--json")
    assert json.loads(capsys.readouterr().out) == {
        "status": "arithmetic_checked",
        "source": "local",
    }
    run("--file", str(path))
    out = capsys.readouterr().out
    assert "hidden" in out and "$" not in out and "%" not in out and str(path) not in out
    run("--file", str(path), "--local-totals", "--json")
    assert json.loads(capsys.readouterr().out)["metrics"] == review_csv(DEMO)
    assert list(tmp_path.iterdir()) == [path] and path.read_text() == DEMO


@pytest.mark.parametrize("args", [[], ["--json"], ["--json", "--local-totals"]])
def test_invalid_input_never_echoes_data_or_paths(tmp_path, capsys, args):
    path = tmp_path / "confidential-book.equity.csv"
    for content in (None, DEMO.replace("60,40", "confidential,40")):
        if content:
            path.write_text(content)
        with pytest.raises(SystemExit) as e:
            run("--file", str(path), *args)
        assert e.value.code == 1
        out, err = capsys.readouterr()
        assert err == "" and "confidential" not in out and "metrics" not in out and "$" not in out
        if "--json" in args:
            assert json.loads(out)["status"] == "review"
