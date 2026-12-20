"""Policy examples must travel in the wheel and never consult account files."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest

from kalshi_toolbox import cli

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ("demo_journal.jsonl", "demo_settlements.jsonl")


def test_explicitly_ship_only_the_two_named_jsonl_files():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]
    declared = config["package-data"]["kalshi_toolbox.data"]
    assert {p for p in declared if p.endswith("jsonl")} == {"fixtures/" + x for x in EXAMPLES}
    assert cli._DEMO_FIXTURES == Path(cli.__file__).parent / "data" / "fixtures"
    assert {p.name for p in cli._DEMO_FIXTURES.iterdir() if p.is_file()} == set(EXAMPLES)


def test_isolated_demo_has_results_without_local_tests_or_runtime(tmp_path):
    fake = tmp_path / "tests" / "fixtures"
    fake.mkdir(parents=True)
    for filename in EXAMPLES:
        (fake / filename).write_text("PRIVATE SAMPLE")
    script = """
import sys
sys.path.insert(0,sys.argv.pop(1))
def guard(event,args):
    if event.startswith('socket.') or event=='subprocess.Popen':
        raise RuntimeError('Unexpected external access')
    if event=='open' and isinstance(args[0],str):
        if args[0].endswith('.env') or 'tests/fixtures' in args[0]:
            raise RuntimeError('Unexpected file access')
sys.addaudithook(guard)
from kalshi_toolbox.cli import main
main()
assert not any(x.startswith(('kalshi_toolbox.config.settings','kalshi_toolbox.clients.')) for x in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-IBS", "-c", script, str(ROOT), "policy", "--demo", "--json"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        env={
            "KALSHI_RUNTIME_DIR": "invalid",
            "HOME": str(tmp_path),
            **{key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ},
        },
    )
    assert result.returncode == 0 and not result.stderr and "PRIVATE" not in result.stdout
    report = json.loads(result.stdout)
    assert report["meta"]["settled_n"] == 26
    assert all(report[name] for name in ("blocks", "warnings", "haircuts"))
    assert list(tmp_path.iterdir()) == [tmp_path / "tests"]


@pytest.mark.parametrize("target", EXAMPLES)
@pytest.mark.parametrize("damage", ["empty", "absent", "corrupt", "short", "changed"])
def test_incomplete_examples_must_not_print_an_empty_success(
    tmp_path, monkeypatch, capsys, target, damage
):
    for name in EXAMPLES:
        contents = (cli._DEMO_FIXTURES / name).read_bytes()
        if name == target:
            if damage == "absent":
                continue
            contents = {
                "empty": b"",
                "corrupt": b"PRIVATE",
                "short": contents.splitlines()[0],
                "changed": contents.replace(b"KXDEMOHC", b"PRIVATE", 1),
            }[damage]
        (tmp_path / name).write_bytes(contents)
    monkeypatch.setattr(cli, "_DEMO_FIXTURES", tmp_path)
    monkeypatch.setattr(sys, "argv", ["kalshi-bot", "policy", "--demo", "--json"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 1
    out = capsys.readouterr()
    assert not out.out and "Reinstall" in out.err
    assert str(tmp_path) not in out.err and "PRIVATE" not in out.err


def test_checkouts_with_windows_newlines_read_the_same_fixtures(tmp_path):
    from kalshi_toolbox.data.demo_samples import policy_samples

    for name in EXAMPLES:
        text = (cli._DEMO_FIXTURES / name).read_text()
        (tmp_path / name).write_bytes(text.replace("\n", "\r\n").encode())
    assert policy_samples(tmp_path) == policy_samples(cli._DEMO_FIXTURES)
