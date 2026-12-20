"""Compare two independently saved, fictional journal/index pairs without account access."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kalshi_toolbox.agent import journal_check
from kalshi_toolbox.agent.pending import apply_receipt
from kalshi_toolbox.agent.request_index import entry, index_path
from tests.test_journal_check import MARKER, _copy, _save, _snapshot
from tests.test_request_terms import order, request


def row(suffix, cost="0.6250"):
    request_id = MARKER + "-request-" + suffix
    intent = request(client_order_id=request_id, request_index=1, rationale=MARKER)
    receipt = order(
        order_id=MARKER + "-order-" + suffix,
        client_order_id=request_id,
        taker_fill_cost_dollars=cost,
    )
    result, changed = apply_receipt(intent, receipt)
    assert changed
    return result


def pair(tmp_path, name, rows):
    path = tmp_path / (MARKER + "-" + name)
    _save(path, rows)
    _save(index_path(path), [entry(r) for r in rows])
    return path


def check(ref, copy, code, capsys):
    status = journal_check.main(["--restore", str(ref), str(copy)])
    output = capsys.readouterr()
    assert not output.err and MARKER not in output.out
    assert status == int(code != "restore_matched")
    assert json.loads(output.out) == {
        "code": code,
        "review_required": code != "restore_matched",
        "scope": "local_restore_only",
        "message": journal_check.MESSAGES[code],
    }


@pytest.mark.parametrize(
    "case,code",
    [
        ("same", "restore_matched"),
        ("older", "restore_short"),
        ("additional", "restore_extra"),
        ("order", "restore_differs"),
        ("receipt", "restore_differs"),
        ("decision", "restore_differs"),
        ("earlier", "restore_differs"),
        ("types", "restore_differs"),
        ("fields", "restore_matched"),
    ],
)
def test_restore_compares_entire_valid_records_in_order(tmp_path, case, code, capsys):
    a, b = row("one"), row("two")
    original = [dict(a, quality=1), b]
    restored = list(original)
    if case == "older":
        restored.pop()
    elif case == "additional":
        restored.append(row("three"))
    elif case == "order":
        restored.reverse()
    elif case == "receipt":
        restored[1] = row("two", cost="0.5000")
    elif case == "decision":
        restored[1] = dict(b, rationale="different note")
    elif case == "earlier":
        restored = [b]
    elif case == "types":
        restored[0] = dict(a, quality=True)
    elif case == "fields":
        restored = [dict(reversed(list(r.items()))) for r in restored]
    ref = pair(tmp_path, "ref", original)
    copy = pair(tmp_path, "copy", restored)
    before = _snapshot(tmp_path)
    assert journal_check.check_copy(ref) == journal_check.check_copy(copy) == "matched"
    if case in ("receipt", "decision", "types"):
        assert index_path(ref).read_bytes() == index_path(copy).read_bytes()
    check(ref, copy, code, capsys)
    assert before == _snapshot(tmp_path)


@pytest.mark.parametrize("side", ["reference", "restored"])
@pytest.mark.parametrize(
    "case,code",
    [
        ("pending", "pending"),
        ("open", "no_receipt"),
        ("legacy", "unindexed"),
        ("empty", "empty"),
        ("missing", "conflict"),
        ("index_missing", "conflict"),
        ("damaged", "conflict"),
        ("unsafe", "not_private"),
        ("other_account", "conflict"),
    ],
)
def test_restore_needs_two_good_pairs(tmp_path, case, code, side, capsys):
    if case == "unsafe" and os.name != "posix":
        pytest.skip("POSIX permission bits")
    bad = _copy(tmp_path, case)
    good = pair(tmp_path, "clean", [row("one")])
    before = _snapshot(tmp_path)
    check(*((bad, good) if side == "reference" else (good, bad)), code, capsys)
    assert before == _snapshot(tmp_path)


def test_cannot_check_a_restore_against_itself(tmp_path, capsys):
    ref = pair(tmp_path, "ref", [row("one")])
    check(ref, ref, "same_files", capsys)
    folder = tmp_path / "subdir"
    folder.mkdir()
    check(ref, folder / ".." / ref.name, "same_files", capsys)
    if os.name == "posix":
        alias = tmp_path / "alias"
        alias.symlink_to(tmp_path, target_is_directory=True)
        check(ref, alias / ref.name, "same_files", capsys)


@pytest.mark.parametrize("during", [1, 2])
@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("partner", [False, True])
def test_any_replacement_during_either_read_requires_review(
    tmp_path, side, partner, during, capsys, monkeypatch
):
    paths = [pair(tmp_path, key, [row("one")]) for key in ("ref", "copy")]
    original = journal_check.read_submission_rows
    target = index_path(paths[side]) if partner else paths[side]
    calls = []

    def swap(path):
        records = original(path)
        calls.append(path)
        if len(calls) == during:
            saved = tmp_path / "held"
            target.rename(saved)
            target.write_bytes(saved.read_bytes())
            target.chmod(0o600)
        return records

    monkeypatch.setattr(journal_check, "read_submission_rows", swap)
    check(*paths, "changed", capsys)


@pytest.mark.parametrize(
    "args", [[], [MARKER], ["--help", MARKER], [MARKER, ""], [MARKER, MARKER, "extra"]]
)
def test_restore_has_no_implicit_input_or_echo(capsys, args):
    assert journal_check.main(["--restore", *args]) == 2
    out = capsys.readouterr()
    assert not out.out and "--restore" in out.err and MARKER not in out.err


@pytest.mark.parametrize(
    "case,code", [("rollback", "restore_short"), ("restored", "restore_matched")]
)
def test_restore_demo_runs_with_only_standard_library(tmp_path, case, code):
    marker = tmp_path / "decision_journal.jsonl"
    marker.write_text(MARKER)
    before = _snapshot(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-BsSE", "-m", "kalshi_toolbox.agent.journal_check", "--example", case],
        cwd=Path(__file__).resolve().parents[1],
        env={
            "KALSHI_RUNTIME_DIR": str(tmp_path),
            "TMPDIR": str(tmp_path),
            **{key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ},
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == int(code != "restore_matched")
    assert not proc.stderr and MARKER not in proc.stdout
    assert json.loads(proc.stdout) == dict(
        scope="fictional_example",
        example=case,
        code=code,
        message=journal_check.MESSAGES[code],
        review_required=code != "restore_matched",
    )
    assert before == _snapshot(tmp_path)


def test_absent_pair_cannot_be_verified_and_never_created(tmp_path, capsys):
    good = pair(tmp_path, "clean", [row("one")])
    missing = tmp_path / (MARKER + "-absent")
    before = _snapshot(tmp_path)
    check(missing, good, "restore_missing", capsys)
    check(good, missing, "restore_missing", capsys)
    assert before == _snapshot(tmp_path)


def test_whole_command_uses_only_named_copies_and_no_account_setup(tmp_path):
    reference = pair(tmp_path, "reference", [row("one"), row("two")])
    restored = pair(tmp_path, "restore", [row("one")])
    before = _snapshot(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-BsSE",
            "-m",
            "kalshi_toolbox.agent.journal_check",
            "--restore",
            str(reference),
            str(restored),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env={
            "KALSHI_RUNTIME_DIR": "invalid-relative",
            **{k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ},
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 1
    assert not result.stderr and MARKER not in result.stdout
    report = json.loads(result.stdout)
    assert report["scope"] == "local_restore_only" and report["code"] == "restore_short"
    assert before == _snapshot(tmp_path)


def test_identical_partial_json_is_not_a_verified_restore(tmp_path, capsys):
    a, b = [pair(tmp_path, suffix, [row("one")]) for suffix in ("a", "b")]
    for target in (a, b):
        with target.open("ab") as f:
            f.write(b'{"unfinished":')
    before = _snapshot(tmp_path)
    check(a, b, "conflict", capsys)
    assert before == _snapshot(tmp_path)
