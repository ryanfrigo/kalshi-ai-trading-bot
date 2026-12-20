"""Two intact, fictional journals can still claim the same request, order or market."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kalshi_toolbox.agent import journal_check
from kalshi_toolbox.agent.request_index import index_path
from tests.test_journal_check import MARKER, _copy, _snapshot, _example
from tests.test_journal_restore import pair, row


def _claim(label, **changes):
    source = row(label)
    return dict(source, terminal_receipt=dict(source["terminal_receipt"], **changes), **changes)


def _check(a, b, code, capsys):
    result = journal_check.main(["--overlap", str(a), str(b)])
    output = capsys.readouterr()
    assert not output.err and MARKER not in output.out
    assert result == int(code != "no_overlap")
    assert json.loads(output.out) == dict(
        scope="two_local_journals",
        code=code,
        message=journal_check.MESSAGES[code],
        review_required=code != "no_overlap",
    )


@pytest.mark.parametrize(
    "case,code",
    [
        ("order", "shared_ids"),
        ("request", "shared_ids"),
        ("both", "shared_ids"),
        ("rejected", "shared_ids"),
        ("void", "shared_ids"),
        ("ticker", "shared_market"),
        ("case", "shared_market"),
        ("foreign", "no_overlap"),
        ("namespaces", "no_overlap"),
        ("similar", "no_overlap"),
    ],
)
def test_overlap_is_symmetric_and_conservative(tmp_path, capsys, case, code):
    base = _claim("one", ticker="MARKET-ONE")
    other = dict(ticker="OTHER")
    if case in ("order", "both"):
        other["order_id"] = base["order_id"]
    if case in ("request", "both"):
        other["client_order_id"] = base["client_order_id"]
    if case == "ticker":
        other["ticker"] = "MARKET-ONE"
    elif case == "case":
        other["ticker"] = "market-one"
    elif case == "namespaces":
        other.update(order_id=base["client_order_id"], client_order_id=base["order_id"])
    elif case == "similar":
        other.update(order_id=base["order_id"].lower(), ticker="MARKET-ONE-B")
    if case in ("void", "rejected"):
        second = _example(case)
        base = _claim("one", ticker="MARKET-ONE", client_order_id=second["client_order_id"])
    else:
        second = _claim("two", **other)
    left = pair(tmp_path, "left", [_claim("early", ticker="EARLY"), base])
    right = pair(tmp_path, "right", [second, _claim("late", ticker="LATE")])
    before = _snapshot(tmp_path)
    assert journal_check.check_copy(left) == journal_check.check_copy(right) == "matched"
    _check(left, right, code, capsys)
    _check(right, left, code, capsys)
    assert before == _snapshot(tmp_path)


@pytest.mark.parametrize(
    "case,code",
    [
        ("pending", "pending"),
        ("open", "no_receipt"),
        ("legacy", "unindexed"),
        ("damaged", "conflict"),
        ("unsafe", "not_private"),
    ],
)
def test_a_broken_copy_cannot_clear_a_comparison(tmp_path, case, code, capsys):
    if case == "unsafe" and os.name != "posix":
        pytest.skip("POSIX permissions")
    bad = _copy(tmp_path, case)
    right = pair(tmp_path, "other", [_claim("clear", ticker="OTHER")])
    before = _snapshot(tmp_path)
    _check(bad, right, code, capsys)
    _check(right, bad, code, capsys)
    assert before == _snapshot(tmp_path)


def test_overlapping_files_and_replaced_evidence_require_review(tmp_path, capsys, monkeypatch):
    left = pair(tmp_path, "left", [row("one")])
    right = pair(tmp_path, "right", [_claim("two", ticker="OTHER")])
    _check(left, left, "same_files", capsys)
    original = journal_check.read_submission_rows

    def swap(path):
        data = original(path)
        if path == right:
            saved = tmp_path / "older"
            index_path(left).rename(saved)
            index_path(left).write_bytes(saved.read_bytes())
            index_path(left).chmod(0o600)
        return data

    monkeypatch.setattr(journal_check, "read_submission_rows", swap)
    _check(left, right, "changed", capsys)


@pytest.mark.parametrize(
    "case,code",
    [("duplicate", "shared_ids"), ("shared", "shared_market"), ("separate", "no_overlap")],
)
def test_offline_overlap_examples_require_no_client(tmp_path, case, code):
    proc = subprocess.run(
        [sys.executable, "-BsSE", "-m", "kalshi_toolbox.agent.journal_check", "--example", case],
        cwd=Path(__file__).resolve().parents[1],
        stdin=subprocess.DEVNULL,
        env={
            "KALSHI_RUNTIME_DIR": "invalid-relative",
            "TMPDIR": str(tmp_path),
            **{k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ},
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == int(code != "no_overlap") and not proc.stderr
    assert json.loads(proc.stdout) == dict(
        scope="fictional_example",
        example=case,
        code=code,
        message=journal_check.MESSAGES[code],
        review_required=code != "no_overlap",
    )
    assert not list(tmp_path.iterdir())


def test_missing_journal_or_unreadable_market_withholds_a_result(tmp_path, capsys):
    good = pair(tmp_path, "valid", [row("one")])
    absent = tmp_path / (MARKER + "-missing")
    invalid = pair(tmp_path, "invalid", [_claim("two", ticker=MARKER + "/OTHER")])
    before = _snapshot(tmp_path)
    _check(good, absent, "overlap_missing", capsys)
    _check(good, invalid, "conflict", capsys)
    assert before == _snapshot(tmp_path)


@pytest.mark.parametrize(
    "args", [[], [MARKER], [MARKER, "--help"], ["", MARKER], [MARKER, MARKER, "extra"]]
)
def test_comparison_requires_two_explicit_files_and_never_echoes_them(capsys, args):
    assert journal_check.main(["--overlap", *args]) == 2
    out = capsys.readouterr()
    assert not out.out and "--overlap" in out.err and MARKER not in out.err
