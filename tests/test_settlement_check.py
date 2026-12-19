"""Confidentiality and recoverability of the local settlement-log preflight."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from kalshi_toolbox import cli
from kalshi_toolbox.agent import settlement_check
from kalshi_toolbox.agent.settle import load_settlements
from kalshi_toolbox.utils.records import RecordError
from tests.test_shared_settlements import SETTLED

ROW = dict(SETTLED, ticker="DO-NOT-PRINT", event="SECRET-EVENT", note="private note")
LINE = json.dumps(ROW)


def invoke(tmp_path, *args, code=0):
    # No site packages, API client, credentials, writes, sockets or config.
    entry = Path(cli.__file__).resolve().parents[1]
    script = """
import os, sys
sys.path.insert(0, sys.argv.pop(1))
def guard(event, args):
    if event.startswith('socket.') or event in ('subprocess.Popen', 'os.system'):
        raise AssertionError(event)
    if event == 'open' and (str(args[0]).endswith('.env') or args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)):
        raise AssertionError('unexpected file access')
sys.addaudithook(guard)
from kalshi_toolbox.cli import main
try:
    main()
finally:
    assert 'kalshi_toolbox.clients.kalshi_client' not in sys.modules
    assert 'kalshi_toolbox.config.settings' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-S", "-c", script, str(entry), "settle", *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
        env={"PATH": os.defpath, "HOME": str(tmp_path)},
    )
    assert result.returncode == code, result.stderr
    assert not result.stderr
    for hidden in (
        "DO-NOT-PRINT",
        "SECRET-EVENT",
        "private note",
        "2.5",
        "1.85",
        ".jsonl",
        str(tmp_path),
    ):
        assert hidden not in result.stdout
    return result.stdout


def test_consistent_file_repeats_ignore_whitespace_and_echo_no_private_values(tmp_path):
    path = tmp_path / "private.jsonl"
    (tmp_path / ".env").write_text("KALSHI_API_KEY_ID=deliberately-invalid")
    path.write_text(LINE + "\n\n" + LINE + "\n")
    before = {f.name: f.read_bytes() for f in tmp_path.iterdir()}
    check = json.loads(invoke(tmp_path, "--check-file", str(path), "--json"))
    assert check == {
        "source": "local_unverified",
        "coverage_verified": False,
        "review_required": False,
        "issues": [],
        "truncated": False,
    }
    assert "coverage" in invoke(tmp_path, "--check-file", str(path)).lower()
    assert before == {f.name: f.read_bytes() for f in tmp_path.iterdir()}


def test_many_problems_include_only_line_numbers_and_known_codes(tmp_path):
    path = tmp_path / "hidden.jsonl"
    rows = [
        LINE,
        "",
        "{",
        '{"ticker":"D","ticker":"duplicate"}',
        json.dumps(dict(ROW, subaccount=3)),
        json.dumps(dict(ROW, ticker=" ")),
        json.dumps(dict(ROW, ticker="OTHER", fee=0.01)),
        json.dumps(dict(ROW, settled_time="changed")),
    ]
    path.write_text("\n".join(rows))
    result = json.loads(invoke(tmp_path, "--check-file", str(path), "--json", code=1))
    assert result["review_required"] and not result["truncated"]
    assert [(issue["line"], issue["code"]) for issue in result["issues"]] == [
        (3, "format"),
        (4, "format"),
        (5, "scope"),
        (6, "market"),
        (7, "cash"),
        (8, "conflict"),
    ]
    assert result["issues"][-1]["earlier_line"] == 1
    human = invoke(tmp_path, "--check-file", str(path), code=1)
    assert "line 8" in human.lower() and "line 1" in human.lower()


@pytest.mark.parametrize("bad", ["0.025000000000000001", "1e-900", "1e900", "NaN", "Infinity"])
def test_never_rounds_invalid_json_to_an_amount_that_happens_to_match(tmp_path, bad):
    path = tmp_path / "cash.jsonl"
    line = LINE.replace("0.025", bad)
    if bad == "1e-900":
        line = line.replace("1.85", "1.875")
    path.write_text(line)
    with pytest.raises(RecordError):
        load_settlements(str(path), strict=True)
    assert json.loads(invoke(tmp_path, "--check-file", str(path), "--json", code=1))[
        "review_required"
    ]


@pytest.mark.parametrize(
    "kind", ["blank", "missing", "directory", "linked", "alias", "fifo", "large", "unicode"]
)
def test_unusable_inputs_never_appear_checked_or_print_paths(tmp_path, kind):
    path = tmp_path / "account.jsonl"
    target = tmp_path / "other"
    target.write_text(LINE)
    if kind == "blank":
        path.write_bytes(b"\n \r\n")
    elif kind == "directory":
        path.mkdir()
    elif kind == "linked":
        path.symlink_to(target)
    elif kind == "alias":
        os.link(target, path)
    elif kind == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("requires FIFO support")
        os.mkfifo(path)
    elif kind == "large":
        path.write_bytes(LINE.encode() + b" " * (8 << 20))
    elif kind == "unicode":
        path.write_bytes(b"\xff")
    result = json.loads(invoke(tmp_path, "--check-file", str(path), "--json", code=1))
    assert result["review_required"] and result["issues"]
    assert target.read_text() == LINE


def test_limited_diagnostics_and_no_write_even_after_many_errors(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("DO-NOT-PRINT\n" * 200)
    result = json.loads(invoke(tmp_path, "--check-file", str(path), "--json", code=1))
    assert result["truncated"] and len(result["issues"]) == 12


@pytest.mark.parametrize("kind", ["replace", "append"])
def test_changing_copy_cannot_receive_a_clean_result(tmp_path, monkeypatch, kind):
    target = tmp_path / "in-progress"
    target.write_text(LINE)
    parse = settlement_check.loads

    def changing(*args, **kwargs):
        if kind == "replace":
            replacement = tmp_path / "next"
            replacement.write_text(LINE)
            replacement.replace(target)
        else:
            with target.open("a") as stream:
                stream.write("\n{")
        return parse(*args, **kwargs)

    monkeypatch.setattr(settlement_check, "loads", changing)
    review = settlement_check.check_file(str(target))
    assert review["review_required"] and review["issues"] == [{"code": "file"}]


def test_json_alone_cannot_fall_through_to_account_access(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = cli.build_parser().parse_args(["settle", "--json"])
    with pytest.raises(SystemExit, match="offline check"):
        args.func(args)
    assert not list(tmp_path.iterdir())


def test_fictional_wrong_units_and_corrected_replay_run_away_from_checkout(tmp_path):
    report = json.loads(invoke(tmp_path, "--demo", "--json"))
    assert report["source"] == "fictional"
    assert report["before"]["issues"] == [{"line": 2, "code": "cash"}]
    assert not report["after"]["review_required"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("flags", [("--demo", "--check-file", "f"), ("--check-file",)])
def test_conflicting_or_missing_input_stops_in_parser(flags):
    with pytest.raises(SystemExit) as error:
        cli.build_parser().parse_args(["settle", *flags])
    assert error.value.code == 2
