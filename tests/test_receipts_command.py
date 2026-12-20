"""The entire receipt lesson runs without site packages, accounts or downloads."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from kalshi_toolbox.agent import activity, fill_audit
from kalshi_toolbox.agent.activity_example import DEMO

MODULE = "kalshi_toolbox.agent.receipts"
ROOT = Path(__file__).resolve().parents[1]


def run(home, *args):
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-m", MODULE, *args],
        cwd=home,
        env={"HOME": str(home), "PYTHONPATH": str(ROOT), "KALSHI_RUNTIME_DIR": "PRIVATE-MARKER"},
        capture_output=True,
        text=True,
        timeout=12,
    )
    assert not result.stderr
    assert str(home) not in result.stdout and "PRIVATE-MARKER" not in result.stdout
    return result


def test_demo_runs_real_checks_and_labels_the_unchanged_balance(tmp_path):
    result = run(tmp_path, "--demo", "--json")
    assert not result.returncode
    report = json.loads(result.stdout)
    assert report["status"] == "matched" and report["source"] == "fictional"
    assert report["swapped"] == "fee" and report["equal_totals"] is True
    assert report["coverage_verified"] is False
    shown = run(tmp_path, "--demo")
    assert not shown.returncode
    for word in ("fictional", "fee", "same", "matched", "ownership", "--example"):
        assert word in shown.stdout.lower()
    assert not list(tmp_path.iterdir())


def test_example_files_replay_without_dates_or_figures_in_local_results(tmp_path):
    inputs = {}
    for key in ("ledger", "swapped", "pages"):
        result = run(tmp_path, "--example", key)
        assert not result.returncode
        inputs[key] = result.stdout
        (tmp_path / key).write_text(result.stdout)
    assert inputs["ledger"] == DEMO
    assert activity.review_jsonl(inputs["ledger"]) == activity.review_jsonl(inputs["swapped"])
    for key, expected in [("ledger", "matched"), ("swapped", "withheld")]:
        result = run(tmp_path, "--ledger", key, "--pages", "pages", "--json")
        report = json.loads(result.stdout)
        assert report == dict(fill_audit.compare(inputs[key], inputs["pages"]), source="local")
        assert report["status"] == expected
        assert result.returncode == (0 if expected == "matched" else 2)
        if expected == "withheld":
            assert report["reason"] == "fee"
    assert inputs == {p.name: p.read_text() for p in tmp_path.iterdir()}


def test_help_explains_evidence_boundaries(tmp_path):
    result = run(tmp_path, "--help")
    assert not result.returncode
    for token in (
        "--demo",
        "--example",
        "--ledger",
        "--pages",
        "8 MiB",
        "scope",
        "historical",
        "portfolio",
        "cutoff",
        "cursor",
        "UTC",
        "primary",
        "ownership",
    ):
        assert token in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--demo", "--pages", "PRIVATE-MARKER"],
        ["--example", "ledger", "--json"],
        ["--ledger", "PRIVATE-MARKER"],
        ["--demo", "--unknown=PRIVATE-MARKER", "--json"],
        ["--example", "PRIVATE-MARKER"],
        ["--example", "ledger", "--example", "swapped"],
        ["--ledger", "a", "--pages", "a", "--pages", "PRIVATE-MARKER", "--json"],
        ["--led", "PRIVATE-MARKER", "--pages", "b"],
        ["--demo", "--ledger", "PRIVATE-MARKER"],
        ["--ledger", "a", "--pages", "b", "--ledger", "c"],
    ],
)
def test_bad_options_do_not_echo_or_guess_private_paths(tmp_path, args):
    result = run(tmp_path, *args)
    assert result.returncode == 2
    if "--json" in args:
        assert json.loads(result.stdout)["reason"] == "options"
    else:
        assert "--help" in result.stdout


def test_unreadable_inputs_and_hostile_text_leave_no_diagnostics(tmp_path):
    ledger = tmp_path / "a"
    pages = tmp_path / "PRIVATE-MARKER"
    ledger.write_text(DEMO)
    for value, reason in [(None, "input"), ('{"broken":"PRIVATE-MARKER"', "pages")]:
        if value:
            pages.write_text(value)
        result = run(tmp_path, "--pages", pages, "--ledger", ledger, "--json")
        assert result.returncode == 2
        assert json.loads(result.stdout) == dict(
            status="withheld", reason=reason, source="local", coverage_verified=False
        )
        plain = run(tmp_path, "--pages", pages, "--ledger", ledger)
        assert plain.returncode == 2 and "withheld" in plain.stdout.lower()
