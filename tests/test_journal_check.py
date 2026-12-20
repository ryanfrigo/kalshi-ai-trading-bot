"""Run the copy checker with invented evidence and no credentials or dependencies."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kalshi_toolbox.agent import journal_check
from kalshi_toolbox.agent.pending import apply_receipt
from kalshi_toolbox.agent.request_index import entry, index_path
from tests.test_request_terms import acknowledged, order, request

MARKER = "DO_NOT_SHARE"


def _save(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    path.chmod(0o600)


def _example(case):
    pending = request(request_index=1, rationale=MARKER)
    if case == "pending":
        return pending
    if case == "open":
        return acknowledged(pending)
    if case == "rejected":
        return dict(pending, status="rejected", order_outcome="rejected", voided=True)
    if case == "legacy":
        return dict(ticker="OTHER", side="yes", action="buy", count=1, order_id="earlier")
    receipt = order()
    if case == "void":
        receipt.update(fill_count_fp="0", taker_fill_cost_dollars="0")
    row, changed = apply_receipt(pending, receipt)
    assert changed
    return row


def _copy(tmp_path, case):
    path = tmp_path / (MARKER + ".jsonl")
    index = index_path(path)
    row = _example(case)
    rows = [row]
    if case == "mixed":
        rows.insert(0, _example("legacy"))
    if case == "duplicate":
        rows *= 2
    if case != "legacy":
        _save(index, [entry(r) for r in rows if "request_index" in r])
    if case == "mutated":
        row["price"] = 0.4
    elif case == "unpaired":
        row["requested_price"] = 0.41
    elif case == "other_account":
        row["subaccount_number"] = 2
    _save(path, rows)
    if case == "empty":
        index.rename(tmp_path / "displaced")
        path.write_text("")
    elif case == "missing":
        path.rename(tmp_path / "lost")
    elif case == "index_missing":
        index.rename(tmp_path / "lost")
    elif case == "damaged":
        index.write_text("broken " + MARKER)
    elif case == "unsafe":
        path.chmod(0o644)
    return path


def _snapshot(tmp_path):
    return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.iterdir()}


@pytest.mark.parametrize(
    "case,expected",
    [
        ("partial", "matched"),
        ("void", "matched"),
        ("rejected", "matched"),
        ("pending", "pending"),
        ("open", "no_receipt"),
        ("legacy", "unindexed"),
        ("mixed", "unindexed"),
        ("empty", "empty"),
        ("missing", "conflict"),
        ("index_missing", "conflict"),
        ("unpaired", "conflict"),
        ("damaged", "conflict"),
        ("duplicate", "conflict"),
        ("mutated", "conflict"),
        ("other_account", "conflict"),
        ("unsafe", "not_private"),
    ],
)
def test_only_consistent_indexed_copies_pass(tmp_path, case, expected, capsys):
    if case == "unsafe" and os.name != "posix":
        pytest.skip("POSIX permissions")
    path = _copy(tmp_path, case)
    before = _snapshot(tmp_path)
    rc = journal_check.main([str(path)])
    out = capsys.readouterr()
    assert MARKER not in str(out) and not out.err
    assert json.loads(out.out) == dict(
        scope="local_copy_only",
        code=expected,
        message=journal_check.MESSAGES[expected],
        review_required=expected != "matched",
    )
    assert rc == (0 if expected == "matched" else 1)
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("member", ["journal", "index"])
def test_replacement_with_identical_contents_fails_the_check(tmp_path, member, monkeypatch):
    path = _copy(tmp_path, "partial")
    target = path if member == "journal" else index_path(path)
    original = journal_check.read_submission_rows

    def swapped(*args, **kwargs):
        rows = original(*args, **kwargs)
        saved = tmp_path / "saved"
        target.rename(saved)
        target.write_bytes(saved.read_bytes())
        target.chmod(0o600)
        return rows

    monkeypatch.setattr(journal_check, "read_submission_rows", swapped)
    assert journal_check.check_copy(path) == "changed"


@pytest.mark.parametrize("args", [[], ["--" + MARKER], [MARKER, "extra"]])
def test_invalid_arguments_do_not_echo_input_or_try_a_default(args, capsys):
    assert journal_check.main(args) == 2
    output = capsys.readouterr()
    assert not output.out and "COPY" in output.err and MARKER not in output.err


def test_missing_copy_always_needs_review(tmp_path):
    assert journal_check.check_copy(tmp_path / "absent") == "missing"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("case", ["partial", "pending", "index_missing"])
def test_standard_library_only_offline_command(tmp_path, case):
    path = _copy(tmp_path, case)
    before = _snapshot(tmp_path)
    result = subprocess.run(
        [sys.executable, "-BsSE", "-m", "kalshi_toolbox.agent.journal_check", str(path)],
        cwd=Path(__file__).resolve().parents[1],
        env={
            "KALSHI_RUNTIME_DIR": "INVALID_RELATIVE",
            **{key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ},
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == (0 if case == "partial" else 1)
    assert not result.stderr and MARKER not in result.stdout
    assert json.loads(result.stdout)["scope"] == "local_copy_only"
    assert _snapshot(tmp_path) == before


def test_help_emphasizes_the_limit(capsys):
    assert journal_check.main(["--help"]) == 0
    out = capsys.readouterr()
    assert not out.err and "COPY" in out.out
    assert "old backup" in out.out and "exchange" in out.out


def test_storage_errors_do_not_escape_or_echo_exception(monkeypatch, tmp_path, capsys):
    def denied(*args):
        raise PermissionError(MARKER)

    monkeypatch.setattr(journal_check, "record_version", denied)
    assert journal_check.main([str(tmp_path / MARKER)]) == 1
    out = capsys.readouterr()
    assert not out.err and MARKER not in out.out
    assert json.loads(out.out)["code"] == "unreadable"


@pytest.mark.parametrize("member", ["index", "journal"])
@pytest.mark.parametrize("mode", ["alias", "directory", "shared"])
def test_links_and_directories_need_review(tmp_path, member, mode):
    path = _copy(tmp_path, "partial")
    target = index_path(path) if member == "index" else path
    saved = tmp_path / "saved"
    target.rename(saved)
    if mode == "alias":
        target.symlink_to(saved)
    elif mode == "directory":
        target.mkdir()
    else:
        os.link(saved, target)
    assert journal_check.check_copy(path) == "conflict"


def test_local_operator_notes_are_outside_the_request_check(tmp_path):
    path = _copy(tmp_path, "partial")
    row = json.loads(path.read_text())
    _save(path, [dict(row, rationale="New note")])
    assert journal_check.check_copy(path) == "matched"


def test_unresolved_takes_priority_over_older_rows(tmp_path):
    path = _copy(tmp_path, "pending")
    _save(path, [_example("legacy"), _example("pending")])
    assert journal_check.check_copy(path) == "pending"
