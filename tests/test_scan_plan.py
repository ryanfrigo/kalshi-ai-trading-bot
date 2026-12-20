"""The planning estimate runs without a provider, account, config or site packages."""

import json
import os
import subprocess
import sys
from decimal import Decimal, Inexact, localcontext
from pathlib import Path

import pytest

from kalshi_toolbox.agent.scan_plan import estimate, main

EXAMPLE = {
    "days": 30,
    "markets_per_scan": 20,
    "scans_per_day": 12,
    "extra_percent": 19,
    "call_price_usd": "0.007",
    "daily_budget_usd": "2",
    "simulated_net_usd": "53.41",
}


def test_full_bill_includes_the_sub_cent_overrun():
    with localcontext() as ctx:
        ctx.prec = 2
        ctx.traps[Inexact] = True
        report = estimate(EXAMPLE)
        assert ctx.prec == 2
    assert report["status"] == "over_budget"
    assert report["base_calls_per_day"] == 240
    assert report["extra_calls_per_day"] == 46
    assert report["calls_per_day"] == 286
    assert report["total_calls"] == 8580
    assert report["daily_cost_usd"] == "2.002000"
    assert report["budget_left_usd"] == "-0.002000"
    assert report["run_cost_usd"] == "60.060000"
    assert report["adjusted_net_usd"] == "-6.650000"
    assert report["budget_scans_per_day"] == 11
    assert report["covered_scans_per_day"] == 10
    assert estimate(dict(EXAMPLE, scans_per_day=11))["adjusted_net_usd"] == "-1.610000"
    assert estimate(dict(EXAMPLE, scans_per_day=10))["adjusted_net_usd"] == "3.430000"


def test_round_each_day_and_keep_counting_after_the_budget_runs_out():
    result = estimate(
        dict(
            EXAMPLE,
            markets_per_scan=1,
            scans_per_day=1,
            extra_percent=1,
            daily_budget_usd="0",
            call_price_usd="0.000001",
        )
    )
    assert result["budget_scans_per_day"] == 0
    assert result["total_calls"] == 60
    assert result["run_cost_usd"] == "0.000060"
    assert result["adjusted_net_usd"] == "53.409940"


@pytest.mark.parametrize("extra", [0, 1, 19, 25, 99, 100])
@pytest.mark.parametrize("markets", [1, 7, 20, 80])
def test_scan_limits_by_exhaustion(extra, markets):
    # Count each individual surcharge without sharing the inverse formula.
    costs = [((markets * n * (100 + extra) + 99) // 100) * 7 for n in range(500)]
    data = estimate(dict(EXAMPLE, markets_per_scan=markets, extra_percent=extra))
    assert data["budget_scans_per_day"] == max(i for i, cost in enumerate(costs) if cost <= 2000)
    assert data["covered_scans_per_day"] == max(
        i for i, cost in enumerate(costs) if cost * 30 <= 53410
    )


def test_no_cost_no_headroom_and_unavailable_outcomes_are_distinct():
    idle = estimate(dict(EXAMPLE, scans_per_day=0, simulated_net_usd="-1.23", daily_budget_usd="0"))
    assert idle["calls_per_day"] == 0
    assert idle["status"] == "within_budget"
    assert idle["adjusted_net_usd"] == "-1.230000"
    assert idle["covered_scans_per_day"] is None
    equal = estimate(dict(EXAMPLE, simulated_net_usd="60.06", daily_budget_usd="2.002"))
    assert equal["budget_left_usd"] == equal["adjusted_net_usd"] == "0.000000"
    assert equal["status"] == "within_budget"
    assert equal["covered_scans_per_day"] == equal["budget_scans_per_day"] == 12
    nothing = estimate(dict(EXAMPLE, simulated_net_usd="0"))
    assert nothing["covered_scans_per_day"] == 0
    without = estimate({k: v for k, v in EXAMPLE.items() if k != "simulated_net_usd"})
    assert "adjusted_net_usd" not in without and "covered_scans_per_day" not in without
    assert without["run_cost_usd"] == "60.060000"


@pytest.mark.parametrize(
    "key,bad",
    [
        ("days", True),
        ("days", 0),
        ("days", 1.0),
        ("markets_per_scan", -1),
        ("markets_per_scan", "10"),
        ("scans_per_day", -2),
        ("scans_per_day", 0.0),
        ("scans_per_day", False),
        ("extra_percent", 101),
        ("extra_percent", -1),
        ("daily_budget_usd", 2),
        ("daily_budget_usd", "-1"),
        ("daily_budget_usd", ""),
        ("call_price_usd", 0.007),
        ("call_price_usd", "0"),
        ("call_price_usd", "0.0000001"),
        ("call_price_usd", Decimal("0.2")),
        ("call_price_usd", "1e-2"),
        ("call_price_usd", "NaN"),
        ("simulated_net_usd", "+3.12"),
        ("simulated_net_usd", " 3.12"),
        ("simulated_net_usd", None),
        ("simulated_net_usd", "-4.0000000"),
        ("simulated_net_usd", "100000000000000000"),
        ("unknown", "private-canary"),
    ],
)
def test_no_coercion_or_ignored_extra_fields(key, bad):
    with pytest.raises(ValueError):
        estimate({**EXAMPLE, key: bad})


def test_no_implicit_defaults_for_rates_or_schedule():
    for key in set(EXAMPLE) - {"simulated_net_usd"}:
        with pytest.raises(ValueError):
            estimate({k: v for k, v in EXAMPLE.items() if k != key})
    for bad in ([], "plan", None):
        with pytest.raises(ValueError):
            estimate(bad)


@pytest.mark.parametrize("args", [[], ["--demo", "--stdin"], ["--dem"], ["--private-canary"]])
def test_options_never_echo_unknown_arguments(capsys, args):
    assert main([*args, "--json"]) == 2
    output = capsys.readouterr()
    assert not output.err and "private-canary" not in output.out
    assert json.loads(output.out)["status"] == "withheld"


def run(tmp_path, args, content=b""):
    root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [sys.executable, "-BS", "-m", "kalshi_toolbox.agent.scan_plan", *args],
        cwd=tmp_path,
        input=content,
        env={"PATH": os.defpath, "PYTHONPATH": str(root), "HOME": str(tmp_path)},
        capture_output=True,
        timeout=8,
    )


def test_stdin_unavailable(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", None)
    assert main(["--stdin", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "withheld"


def test_whole_plan_bound_and_microdollar_precision():
    with pytest.raises(ValueError):
        estimate(dict(EXAMPLE, days=1_000_001))
    report = estimate(
        dict(
            EXAMPLE,
            simulated_net_usd="-0.000001",
            daily_budget_usd="0.000001",
            call_price_usd="0.000001",
            days=1,
            markets_per_scan=1,
            scans_per_day=1,
            extra_percent=0,
        )
    )
    assert report["adjusted_net_usd"] == "-0.000002"
    assert report["budget_left_usd"] == "0.000000"
    assert report["budget_scans_per_day"] == 1
    assert report["covered_scans_per_day"] is None


def test_cli_uses_only_explicit_stdin_and_never_writes_a_file(tmp_path):
    demo = run(tmp_path, ["--demo", "--json"], b"private-canary")
    assert demo.returncode == 1 and not demo.stderr
    assert json.loads(demo.stdout)["source"] == "fictional"
    assert json.loads(demo.stdout)["adjusted_net_usd"] == "-6.650000"
    custom = run(
        tmp_path, ["--stdin", "--json"], json.dumps(dict(EXAMPLE, scans_per_day=11)).encode()
    )
    assert custom.returncode == 0 and not custom.stderr
    report = json.loads(custom.stdout)
    assert report["source"] == "scenario"
    assert report["status"] == "within_budget" and report["adjusted_net_usd"] == "-1.610000"
    text = run(tmp_path, ["--demo"])
    assert text.returncode == 1 and not text.stderr and b"over budget" in text.stdout
    assert b"2.002000" in text.stdout and b"60.060000" in text.stdout
    idle = dict(EXAMPLE, scans_per_day=0, simulated_net_usd="-1.00")
    loss = run(tmp_path, ["--stdin"], json.dumps(idle).encode())
    assert loss.returncode == 0 and b"already negative" in loss.stdout
    del idle["simulated_net_usd"]
    cost_only = run(tmp_path, ["--stdin"], json.dumps(idle).encode())
    assert cost_only.returncode == 0 and b"Simulated net" not in cost_only.stdout
    unknown = run(tmp_path, ["--opaque"])
    assert unknown.returncode == 2 and b"withheld" in unknown.stdout and not unknown.stderr
    assert list(tmp_path.iterdir()) == []


def test_invalid_json_is_withheld_without_disclosing_the_input(tmp_path):
    example = json.dumps(EXAMPLE).encode()
    for content in (
        b"",
        b"private-canary",
        b"\xff",
        example + b" {}",
        example + b" " * 4096,
        b'{"days": 1,' + example[1:],
        example.replace(b"30", b"NaN", 1),
        example.replace(b'"0.007"', b'"private-canary"'),
        b"[" * 1800 + b"]" * 1800,
    ):
        bad = run(tmp_path, ["--stdin", "--json"], content)
        assert bad.returncode == 2 and not bad.stderr and b"private-canary" not in bad.stdout
        report = json.loads(bad.stdout)
        assert report["status"] == "withheld" and "run_cost_usd" not in report
