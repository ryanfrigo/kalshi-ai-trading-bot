"""Two copies of the same fictional period. No credentials, network or user files."""

import json
import os
import subprocess
import sys
from fractions import Fraction

import pytest

from kalshi_toolbox.agent import month_examples
from tests.test_months_command import PERIODS, ROOT


def run(root, *args):
    # Set the audit hook before importing the review command.
    script = """
import os,runpy,sys
sys.path.insert(0, sys.argv.pop(1))
def guard(event, args):
    if event.startswith("socket.") or event in ("os.system", "subprocess.Popen"):
        raise SystemExit(90)
    if event == "open" and (str(args[0]).endswith(".env") or
            args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)):
        raise SystemExit(91)
sys.addaudithook(guard)
runpy.run_module("kalshi_toolbox.agent.revisions", run_name="__main__")
"""
    result = subprocess.run(
        [sys.executable, "-BSI", "-c", script, str(ROOT), *args],
        cwd=root,
        env={"HOME": str(root), "PATH": os.defpath},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.stderr == ""
    assert "PRIVATE" not in result.stdout and str(root) not in result.stdout
    return result


def test_change_in_peak_updates_drawdown_and_nothing_else(tmp_path):
    result = run(tmp_path, "--demo", "--json")
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["status"] == "changed" and report["source"] == "fictional"
    assert report["coverage_verified"] is False
    assert report["inputs_changed"] == {"ledgers": ["2032-01"], "receipts": []}
    assert list(report["months"]) == PERIODS
    totals = report["totals"]
    trough = Fraction(10190, 10000) * Fraction(14490, 15190)
    for version, peak in [("before", 10290), ("after", 10390)]:
        assert totals["net_pnl_usd"][version] == "-3.650000"
        assert totals["time_weighted_return_pct"][version] == "-1.310647"
        expected = (1 - trough / Fraction(peak, 10000)) * 100
        assert totals["max_observed_drawdown_pct"][version] == f"{float(expected):.6f}"
    for period in report["months"].values():
        assert period["net_pnl_usd"]["before"] == period["net_pnl_usd"]["after"]
    text = run(tmp_path, "--demo")
    assert text.returncode == 1
    assert "fictional" in text.stdout.lower() and "drawdown" in text.stdout.lower()
    assert "5.535328" in text.stdout and "6.444516" in text.stdout
    assert not list(tmp_path.iterdir())


def write_copy(directory, files):
    directory.mkdir()
    for month, text in files.items():
        (directory / f"{month}.jsonl").write_text(
            text.replace("fictional-bid", "PRIVATE-MARK").replace("fiction", "PRIVATE")
        )


@pytest.fixture
def copies(tmp_path):
    args = []
    for version in ("before", "after"):
        ledger, receipts = (tmp_path / f"PRIVATE-{version}-{kind}" for kind in ("ledger", "pages"))
        write_copy(ledger, month_examples.examples())
        write_copy(receipts, month_examples.receipt_examples())
        args += ["--" + version, ledger, receipts]
    return [*args, "--start", PERIODS[0], "--end", PERIODS[-1]]


def snapshot(root):
    return {
        p: (p.stat().st_mtime_ns, p.read_bytes())
        for p in root.rglob("*")
        if p.is_file() and not p.is_symlink()
    }


def test_no_dates_metrics_or_filenames_without_local_opt_in(tmp_path, copies):
    def summary(code, state):
        initial = snapshot(tmp_path)
        for extra in [(), ("--json",)]:
            result = run(tmp_path, *copies, *extra)
            assert result.returncode == code and state in result.stdout.lower()
            assert not any(ch.isdigit() for ch in result.stdout)
            if extra:
                assert set(json.loads(result.stdout)) == {
                    "source",
                    "status",
                    "coverage_verified",
                    "note",
                }
        assert initial == snapshot(tmp_path)

    summary(0, "unchanged")
    ledger = copies[4] / "2032-01.jsonl"
    ledger.write_text(ledger.read_text().replace('"0.80"', '"0.90"'))
    summary(1, "changed")
    detailed = run(tmp_path, *copies, "--local-totals", "--json")
    local = json.loads(detailed.stdout)
    fiction = json.loads(run(tmp_path, "--demo", "--json").stdout)
    assert detailed.returncode == 1
    assert local["source"] == "local"
    for key in ("months", "totals", "inputs_changed"):
        assert local[key] == fiction[key]
    assert "ALPHA" not in detailed.stdout


@pytest.mark.parametrize("index", [1, 2, 4, 5])
def test_even_a_text_edit_with_equal_numbers_is_visible(tmp_path, copies, index):
    path = copies[index] / "2032-02.jsonl"
    path.write_text(" " + path.read_text())
    result = run(tmp_path, *copies, "--json", "--local-totals")
    assert result.returncode == 1
    report = json.loads(result.stdout)
    group = "ledgers" if index in (1, 4) else "receipts"
    assert report["inputs_changed"][group] == ["2032-02"]
    assert all(pair["before"] == pair["after"] for pair in report["totals"].values())


def held(result):
    assert result.returncode == 2
    body = json.loads(result.stdout)
    assert body["status"] == "withheld"
    assert set(body) == {"status", "reason", "note"}
    assert "2032-" not in result.stdout and "ALPHA" not in result.stdout


@pytest.mark.parametrize("index", [1, 2, 4, 5])
@pytest.mark.parametrize("damage", ["missing", "empty", "link", "extra"])
def test_either_incomplete_snapshot_hides_every_value(tmp_path, copies, index, damage):
    path = copies[index] / "2032-02.jsonl"
    if damage == "missing":
        path.unlink()
    elif damage == "empty":
        path.write_bytes(b"")
    elif damage == "link":
        other = path.with_suffix(".original")
        path.rename(other)
        path.symlink_to(other)
    else:
        path.write_text(path.read_text() + '{"PRIVATE":"ALPHA"}\n')
    before = snapshot(tmp_path)
    held(run(tmp_path, *copies, "--json", "--local-totals"))
    assert before == snapshot(tmp_path)


@pytest.mark.parametrize("field", ["scope", "policy", "same", "request"])
def test_no_mixed_scope_policy_self_comparison_or_conflicted_request(tmp_path, copies, field):
    if field == "same":
        copies[4:6] = copies[1:3]
    elif field == "request":
        bad = month_examples.receipt_examples(conflict=True)
        (copies[5] / "2032-03.jsonl").write_text(bad["2032-03"].replace("fiction", "PRIVATE"))
    else:
        for path in (copies[4], copies[5]):
            for file in path.glob("*.jsonl"):
                key = '"PRIVATE"' if field == "scope" else '"PRIVATE-MARK"'
                file.write_text(file.read_text().replace(key, '"PRIVATE-other"'))
    result = run(tmp_path, *copies, "--local-totals", "--json")
    held(result)
    if field in ("scope", "policy"):
        assert json.loads(result.stdout)["reason"] == "scope"


def test_an_earlier_file_replaced_during_later_checks_stays_withheld(
    tmp_path, copies, monkeypatch, capsys
):
    from kalshi_toolbox.agent import activity, revisions

    def changed(texts):
        nonlocal calls
        result = original(texts)
        calls += 1
        if calls == 2:
            old = copies[1] / "2032-01.jsonl"
            replacement = tmp_path / "PRIVATE-copy"
            replacement.write_bytes(old.read_bytes())
            replacement.replace(old)
        return result

    original, calls = activity._review_months, 0
    monkeypatch.setattr(activity, "_review_months", changed)
    assert revisions.main([*map(str, copies), "--local-totals", "--json"]) == 2
    assert calls == 2
    report = json.loads(capsys.readouterr().out)
    assert set(report) == {"status", "reason", "note"} and report["status"] == "withheld"


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--demo", "--local-totals"],
        ["--demo", "--after", "PRIVATE", "OTHER"],
        ["--before", "PRIVATE", "OTHER"],
        ["--af", "PRIVATE", "OTHER"],
        ["--demo", "--start", "PRIVATE"],
        ["--bad-option", "PRIVATE"],
    ],
)
def test_options_are_private_and_cannot_mix_data_sources(tmp_path, args):
    held(run(tmp_path, *args, "--json"))


def test_equal_profit_cannot_hide_offsetting_cost_and_rebate(tmp_path, copies):
    ledger = copies[4] / "2032-03.jsonl"
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    for row in rows:
        if row["type"] == "settlement":
            row["fee_cost"] = "0.01"
        if row["type"] == "rebate":
            row["amount"] = "0.03"
    ledger.write_text("".join(json.dumps(row) + "\n" for row in rows))
    detail = run(tmp_path, *copies, "--local-totals", "--json")
    assert detail.returncode == 1
    totals = json.loads(detail.stdout)["totals"]
    assert totals["net_pnl_usd"] == {"before": "-3.650000", "after": "-3.650000"}
    assert totals["fees_usd"] == {"before": "0.170000", "after": "0.180000"}
    assert totals["rebates_usd"] == {"before": "0.020000", "after": "0.030000"}


def test_equal_text_can_have_a_byte_order_mark_but_no_shared_files(tmp_path, copies):
    first = copies[1] / "2032-01.jsonl"
    other = copies[4] / "2032-01.jsonl"
    other.write_text(other.read_text(), encoding="utf-8-sig")
    result = run(tmp_path, *copies, "--json")
    assert result.returncode == 0 and json.loads(result.stdout)["status"] == "unchanged"
    other.unlink()
    other.hardlink_to(first)
    held(run(tmp_path, *copies, "--json", "--local-totals"))


def test_receipt_failure_is_actionable_without_printing_either_side(tmp_path, copies):
    bad = month_examples.receipt_examples(conflict=True)
    target = copies[2] / "2032-03.jsonl"
    target.write_text(bad["2032-03"].replace("fiction", "PRIVATE"))
    result = run(tmp_path, *copies, "--json", "--local-totals")
    held(result)
    assert json.loads(result.stdout)["reason"] == "receipts"


def test_help_and_output_make_the_two_versions_interpretable(tmp_path):
    help_text = run(tmp_path, "--help")
    for word in ("--before", "--after", "YYYY-MM.jsonl", "--start", "--end", "--local-totals"):
        assert word in help_text.stdout
    assert "1 for changed" in " ".join(help_text.stdout.split())
    output = run(tmp_path, "--demo")
    for text in ("$0.80", "$0.90", "Net P&L", "Drawdown", "Before", "After"):
        assert text in output.stdout


@pytest.mark.parametrize("bad", ["--start", "--end", "--before", "--after"])
def test_repeated_options_never_replace_a_snapshot(tmp_path, copies, bad):
    i = copies.index(bad)
    extra = copies[i : i + (2 if bad in ("--start", "--end") else 3)]
    held(run(tmp_path, *copies, *extra, "--json", "--local-totals"))
