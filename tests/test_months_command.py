"""Read-only reporting on generated input. Never instantiate an account client."""
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from kalshi_toolbox.agent import activity

MODULE = "kalshi_toolbox.agent.months"
PERIODS = ["2032-01", "2032-02", "2032-03"]
ROOT = Path(__file__).resolve().parents[1]


def run(tmp_path, *args):
    return subprocess.run(
        [sys.executable, "-B", "-S", "-m", MODULE, *args],
        cwd=tmp_path,
        env={"HOME": str(tmp_path), "PYTHONPATH": str(ROOT), "KALSHI_RUNTIME_DIR": "invalid"},
        capture_output=True,
        text=True,
        timeout=15,
    )


def test_fictional_quarter_uses_one_unrounded_series_and_does_not_write(tmp_path):
    result = run(tmp_path, "--demo", "--json")
    assert result.returncode == 0 and not result.stderr
    response = json.loads(result.stdout)
    assert response["source"] == "fictional" and response["status"] == "checked"
    assert list(response["months"]) == PERIODS
    assert response["months"]["2032-02"]["net_pnl_usd"] == "-6.000000"
    assert response["months"]["2032-03"]["net_pnl_usd"] == "1.450000"
    totals = response["totals"]
    assert totals["checkpoints"] == 92
    assert totals["fills"] == 3 and totals["settlements"] == 2
    assert totals["deposits_usd"] == totals["withdrawals_usd"] == "50.000000"
    assert totals["fees_usd"] == "0.170000" and totals["rebates_usd"] == "0.020000"
    assert totals["net_pnl_usd"] == "-3.650000"
    # Independent exact unit valuation before each transfer, in cents.
    peak = Fraction(10290, 10000)
    trough = Fraction(10190, 10000) * Fraction(14490, 15190)
    end = trough * Fraction(9635, 9490)
    assert totals["time_weighted_return_pct"] == f"{float((end-1)*100):.6f}"
    assert totals["max_observed_drawdown_pct"] == f"{float((1-trough/peak)*100):.6f}"
    assert not list(tmp_path.iterdir())


def test_help_and_plain_demo_explain_the_limits(tmp_path):
    usage = run(tmp_path, "--help")
    assert usage.returncode == 0 and not usage.stderr
    for text in [
        "--demo",
        "--directory",
        "--start",
        "--end",
        "--local-totals",
        "YYYY-MM.jsonl",
        "--example-month",
    ]:
        assert text in usage.stdout
    result = run(tmp_path, "--demo")
    assert result.returncode == 0 and not result.stderr
    assert "fictional" in result.stdout.lower() and "-3.650000" in result.stdout
    assert "drawdown" in result.stdout.lower() and "ownership" in result.stdout.lower()
    assert all(month in result.stdout for month in PERIODS)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def copies(tmp_path):
    root = tmp_path / "PRIVATE-MARKER"
    root.mkdir()
    for m in PERIODS:
        result = run(tmp_path, "--example-month", m)
        assert result.returncode == 0 and not result.stderr
        data = result.stdout
        assert all(json.loads(row)["scope"] == "fiction" for row in data.splitlines())
        (root / f"{m}.jsonl").write_text(data.replace("fiction", "PRIVATE-MARKER"))
    return root


def local_args(path):
    return ["--directory", str(path), "--start", PERIODS[0], "--end", PERIODS[-1]]


def test_default_output_has_no_periods_amounts_counts_or_identifiers(copies):
    before = {p: p.read_bytes() for p in copies.iterdir()}
    for opts in ([], ["--json"]):
        result = run(copies.parent, *local_args(copies), *opts)
        assert result.returncode == 0 and not result.stderr
        assert not any(c.isdigit() for c in result.stdout)
        assert "PRIVATE-MARKER" not in result.stdout and "totals" not in result.stdout
        if opts:
            response = json.loads(result.stdout)
            assert response["status"] == "checked" and response["source"] == "local"
            assert set(response) == {"status", "source", "note"}
    assert {p: p.read_bytes() for p in copies.iterdir()} == before


def test_explicit_aggregate_output_matches_the_library_and_excludes_identifiers(copies):
    result = run(copies.parent, *local_args(copies), "--json", "--local-totals")
    assert result.returncode == 0 and not result.stderr
    report = json.loads(result.stdout)
    expected = activity.review_months(copies, start=PERIODS[0], end=PERIODS[-1])
    for key in ("totals", "months"):
        assert report[key] == expected[key]
    assert "PRIVATE-MARKER" not in result.stdout


@pytest.mark.parametrize("error", ["missing", "corrupt", "carry", "reused"])
def test_never_release_partial_results_on_failure(copies, error):
    last = copies / "2032-03.jsonl"
    if error == "missing":
        last.unlink()
    elif error == "corrupt":
        last.write_text("PRIVATE-MARKER")
    else:
        rows = list(map(json.loads, last.read_text().splitlines()))
        if error == "carry":
            for row in rows:
                row["mark_policy"] = "different"
        else:
            first = list(map(json.loads, (copies / "2032-01.jsonl").read_text().splitlines()))
            earlier = next(row["id"] for row in first if row["type"] == "fill")
            next(row for row in rows if row["type"] == "fill")["id"] = earlier
        last.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    for opts in (["--local-totals"], ["--local-totals", "--json"]):
        result = run(copies.parent, *local_args(copies), *opts)
        assert result.returncode == 2 and not result.stderr
        assert "withheld" in result.stdout.lower()
        for term in ["PRIVATE-MARKER", "2032", "_usd", "drawdown", "Traceback", "net_pnl"]:
            assert term not in result.stdout
        if "--json" in opts:
            assert json.loads(result.stdout)["reason"] in {
                "ledger_link",
                "ledger_input",
                "ledger_schema",
                "duplicate",
            }


@pytest.mark.parametrize(
    "bad",
    [
        [],
        ["--demo", "--example-month", "2032-02"],
        ["--start", "PRIVATE-MARKER"],
        ["--example-month", "PRIVATE-MARKER"],
        ["--demo", "--local-totals"],
        ["--dem"],
        ["--demo", "--bad=PRIVATE-MARKER"],
        ["--directory", "PRIVATE-MARKER", "--demo"],
        ["--directory", "PRIVATE-MARKER"],
        ["--example-month", "2032-02", "--json"],
        [
            "--directory",
            "PRIVATE-MARKER",
            "--start",
            "2032-01",
            "--end",
            "2032-03",
            "--end",
            "2032-02",
        ],
    ],
)
def test_invalid_arguments_are_redacted_even_with_bad_options(tmp_path, bad):
    result = run(tmp_path, *bad)
    assert result.returncode == 2 and not result.stderr
    assert "PRIVATE-MARKER" not in result.stdout
    assert "withheld" in result.stdout.lower()
    assert not list(tmp_path.iterdir())
