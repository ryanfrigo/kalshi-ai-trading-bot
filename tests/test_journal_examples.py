"""Exercise the guided examples through the offline copy reader."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from kalshi_toolbox.agent import journal_check
from kalshi_toolbox.agent.request_index import index_path


@pytest.mark.parametrize(
    "case,code",
    [
        ("timeout", "pending"),
        ("accepted", "no_receipt"),
        ("partial", "matched"),
        ("lost", "conflict"),
    ],
)
def test_examples_are_isolated_and_use_actual_checker(tmp_path, monkeypatch, capsys, case, code):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path))
    local = tmp_path / "decision_journal.jsonl"
    local.write_text("PRIVATE TEST DO NOT READ")
    seen = []
    original = journal_check.check_copy

    def inspect(file):
        assert file.is_absolute() and file.parent != tmp_path
        assert index_path(file).is_file()
        seen.append(file)
        if case == "lost":
            assert not file.exists()
        else:
            record = json.loads(file.read_text())
            if case == "partial":
                assert record["count"] == 1.25 and record["original_count"] == 5
                assert record["price"] == 0.5 and record["requested_price"] == 0.6
                assert record["terminal_receipt"]["status"] == "canceled"
            else:
                assert record["count"] == 5 and record["price"] == 0.6
                assert (record.get("status") == "pending") is (case == "timeout")
        return original(file)

    monkeypatch.setattr(journal_check, "check_copy", inspect)
    assert journal_check.main(["--example", case]) == int(code != "matched")
    output = capsys.readouterr()
    assert not output.err and "PRIVATE" not in output.out
    assert json.loads(output.out) == dict(
        scope="fictional_example",
        example=case,
        code=code,
        message=journal_check.MESSAGES[code],
        review_required=code != "matched",
    )
    assert len(seen) == 1 and not seen[0].parent.exists()
    assert local.read_text() == "PRIVATE TEST DO NOT READ" and list(tmp_path.iterdir()) == [local]


@pytest.mark.parametrize("case", ["timeout", "accepted", "partial", "lost"])
def test_examples_work_in_a_bare_interpreter(case, tmp_path):
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-BsSE", "-m", "kalshi_toolbox.agent.journal_check", "--example", case],
        cwd=root,
        capture_output=True,
        text=True,
        env={
            "TMPDIR": str(tmp_path),
            "KALSHI_RUNTIME_DIR": "ignored-relative-path",
            **{key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ},
        },
        timeout=15,
    )
    assert proc.returncode == int(case != "partial")
    assert not proc.stderr and json.loads(proc.stdout)["example"] == case
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "args", [["--example"], ["--example", "private"], ["--example", "lost", "private"]]
)
def test_never_treats_unknown_case_as_a_path(args, capsys):
    assert journal_check.main(args) == 2
    output = capsys.readouterr()
    assert not output.out and "private" not in output.err and "--example" in output.err


def test_no_storage_never_claims_a_match(monkeypatch, capsys):
    def failed(name):
        raise OSError("private location")

    monkeypatch.setattr(journal_check, "example", failed)
    assert journal_check.main(["--example", "partial"]) == 1
    output = capsys.readouterr()
    assert not output.err and "private location" not in output.out
    report = json.loads(output.out)
    assert report["scope"] == "fictional_example" and report["code"] == "unreadable"


def test_interruption_cleans_up_only_the_fictional_copy(tmp_path, monkeypatch):
    from kalshi_toolbox.agent.journal_examples import example

    monkeypatch.chdir(tmp_path)
    local = tmp_path / "decision_journal.jsonl"
    local.write_text("old work")
    with pytest.raises(KeyboardInterrupt):
        with example("accepted") as path:
            assert path.exists() and index_path(path).exists()
            raise KeyboardInterrupt
    assert not path.parent.exists() and local.read_text() == "old work"
    assert list(tmp_path.iterdir()) == [local]
