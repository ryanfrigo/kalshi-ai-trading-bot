"""Fictional pairs can agree on the wrong report. Fix the target independently."""

import json
from pathlib import Path

import pytest

from kalshi_toolbox.agent import months
from tests.test_month_receipts import _copies, _snapshot
from tests.test_months_command import PERIODS, run

PLAN = {"scope": "PRIVATE-MARKER", "start": PERIODS[0], "end": PERIODS[-1]}


@pytest.fixture
def bundle(tmp_path):
    ledger, receipts = _copies(tmp_path)
    plan = tmp_path / "PRIVATE-TARGET.json"
    plan.write_text(json.dumps(PLAN), encoding="utf-8")
    return [
        "--directory",
        str(ledger),
        "--receipts",
        str(receipts),
        "--plan-file",
        str(plan),
    ]


def checked(tmp_path, args, *, totals=False, reason=None):
    before = _snapshot(tmp_path)
    result = run(tmp_path, *args, *(["--local-totals"] if totals else []), "--json")
    assert _snapshot(tmp_path) == before and not result.stderr
    assert "PRIVATE" not in result.stdout
    row = json.loads(result.stdout)
    if reason:
        assert result.returncode == 2 and row["reason"] == reason
        assert row["status"] == "withheld" and set(row) == {"status", "reason", "note"}
        assert "2032" not in result.stdout
    else:
        assert result.returncode == 0 and row["status"] == "checked"
        assert row["receipts"] == "matched" and row["coverage_verified"] is False
        if not totals:
            assert not any(c.isdigit() for c in result.stdout)
            assert "months" not in row and "totals" not in row
    return row


def test_matched_final_month_is_not_the_planned_quarter(tmp_path, bundle):
    narrow = [*bundle[:4], "--start", PERIODS[-1], "--end", PERIODS[-1]]
    short = checked(tmp_path, narrow, totals=True)
    assert short["totals"]["net_pnl_usd"] == "1.450000" and "plan" not in short
    full = checked(tmp_path, bundle, totals=True)
    assert full["plan"] == "matched" and list(full["months"]) == PERIODS
    assert full["totals"]["net_pnl_usd"] == "-3.650000"
    checked(tmp_path, narrow + bundle[4:], reason="options", totals=True)
    checked(tmp_path, bundle + narrow[4:], reason="options", totals=True)


def test_scope_must_match_even_when_every_copy_agrees(tmp_path, bundle):
    for path in tmp_path.rglob("*.jsonl"):
        path.write_text(
            path.read_text().replace("PRIVATE-MARKER", "other"), encoding="utf-8"
        )
    checked(tmp_path, [*bundle[:4], "--start", PERIODS[0], "--end", PERIODS[-1]])
    checked(tmp_path, bundle, totals=True, reason="scope")


def test_default_report_shows_only_a_match_against_the_supplied_plan(tmp_path, bundle):
    assert checked(tmp_path, bundle)["plan"] == "matched"
    result = run(tmp_path, *bundle)
    assert result.returncode == 0 and not result.stderr
    assert "plan" in result.stdout and "Coverage unverified" in result.stdout
    assert "PRIVATE" not in result.stdout and not any(
        c.isdigit() for c in result.stdout
    )


@pytest.mark.parametrize("month", PERIODS)
@pytest.mark.parametrize("index,reason", [(1, "ledger_input"), (3, "receipt_input")])
def test_even_the_quiet_month_must_be_present(tmp_path, bundle, month, index, reason):
    (Path(bundle[index]) / (month + ".jsonl")).rename(tmp_path / "omitted")
    checked(tmp_path, bundle, totals=True, reason=reason)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        b"\xff",
        b"[]",
        b'{"scope":"PRIVATE","scope":"PRIVATE-MARKER","start":"2032-01","end":"2032-03"}',
        b"[" * 2000 + b"]" * 2000,
        (json.dumps(PLAN) + " " * 4096).encode(),
        {"scope": "PRIVATE-MARKER"},
        dict(PLAN, extra=True),
        dict(PLAN, scope=""),
        dict(PLAN, scope="two words"),
        dict(PLAN, end="2032-00"),
        dict(PLAN, start=False),
        dict(PLAN, start="2032-04"),
        dict(PLAN, start="2026-03"),
    ],
)
def test_invalid_plan_never_falls_back_to_directory_dates(tmp_path, bundle, bad):
    path = Path(bundle[-1])
    if bad is None:
        path.rename(tmp_path / "away")
    else:
        path.write_bytes(json.dumps(bad).encode() if type(bad) is dict else bad)
    checked(tmp_path, bundle, totals=True, reason="plan_input")


def test_plan_must_stay_the_same_until_the_last_receipt_check(
    tmp_path, bundle, monkeypatch, capsys
):
    original = months._paired
    target = Path(bundle[-1])
    replacement = tmp_path / "other"
    replacement.write_bytes(target.read_bytes())

    def race(*args, **kwargs):
        result = original(*args, **kwargs)
        assert result["status"] == "checked"
        replacement.replace(target)
        return result

    monkeypatch.setattr(months, "_paired", race)
    assert months.main([*bundle, "--local-totals", "--json"]) == 2
    out, err = capsys.readouterr()
    assert not err and "PRIVATE" not in out and not replacement.exists()
    report = json.loads(out)
    assert (
        set(report) == {"status", "reason", "note"} and report["reason"] == "plan_input"
    )


def test_reject_unsafe_or_ambiguous_modes(tmp_path, bundle):
    for invalid in (
        bundle[:2] + bundle[4:],
        bundle + bundle[4:],
        ["--demo", *bundle[4:]],
        [*bundle, "--start", PERIODS[0]],
        [*bundle, "--end", ""],
        [*bundle[:-1], "  "],
    ):
        checked(tmp_path, invalid, reason="options")
    p = Path(bundle[-1])
    (tmp_path / "other").hardlink_to(p)
    checked(tmp_path, bundle, reason="plan_input")


@pytest.mark.parametrize("month, page", [(0, 1), (1, 1), (1, 2), (2, 1)])
@pytest.mark.parametrize("fault", ["scope", "min_ts", "max_ts", "subaccount"])
def test_even_empty_pages_must_cover_the_entire_month_and_primary_account(
    tmp_path, bundle, month, page, fault
):
    file = Path(bundle[3]) / (PERIODS[month] + ".jsonl")
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    record = rows[page]
    if fault == "scope":
        record["scope"] = "PRIVATE-OTHER"
    else:
        record["query"][fault] += -1 if fault == "max_ts" else 1
    file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    reason = "receipt_scope" if fault == "scope" else "receipt_query"
    checked(tmp_path, bundle, totals=True, reason=reason)


def test_plan_never_overrides_a_conflict_or_proves_provenance(tmp_path, bundle):
    path = Path(bundle[3]) / "2032-03.jsonl"
    source = path.read_text()
    path.write_text(source.replace('"r2"', '"r1"'))
    checked(tmp_path, bundle, totals=True, reason="receipt_identity")
    path.write_text(source)
    # Deliberately relabel every input including the plan. There is no witness
    # outside these copies. A match still cannot certify the underlying account.
    for item in tmp_path.rglob("*"):
        if item.is_file():
            item.write_text(item.read_text().replace("PRIVATE-MARKER", "PRIVATE-OTHER"))
    assert checked(tmp_path, bundle)["coverage_verified"] is False
