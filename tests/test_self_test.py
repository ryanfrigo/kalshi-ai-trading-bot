"""Public troubleshooting must be reproducible without reading the user's state."""

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from kalshi_toolbox import cli

ROOT = Path(__file__).resolve().parents[1]
CANARY = "private-sentinel"
CHECKS = {"python", "dependencies", "reports", "quote", "receipt", "sqlite"}


def run_isolated(directory):
    # Run in a fresh interpreter so a prior config import cannot mask a dependency.
    code = r"""
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv.pop(1))
denied = []
def audit(name, args):
    if name == "open":
        file, _, flags = args
        if isinstance(file, int):
            return
        item = Path(os.fsdecode(file))
        mode = flags & (os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_RDWR)
        if not mode and item.name not in (".env", "key.pem", "account.db"):
            return
    elif name not in {"socket.connect", "socket.getaddrinfo", "subprocess.Popen"}:
        return
    denied.append(name)
    raise PermissionError("private-sentinel")
sys.addaudithook(audit)
from kalshi_toolbox.cli import main
main()
assert not denied
assert "kalshi_toolbox.config.settings" not in sys.modules
assert "kalshi_toolbox.clients.kalshi_client" not in sys.modules
"""
    return subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, str(ROOT), "self-test", "--json"],
        env={
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(directory),
            "KALSHI_PRIVATE_KEY_PATH": str(directory / "key.pem"),
            "KALSHI_API_KEY": CANARY,
            "OPENROUTER_API_KEY": CANARY,
            "TRADING_MODE": "live",
        },
        cwd=directory,
        timeout=15,
        check=True,
        capture_output=True,
        text=True,
    )


def test_clean_and_decoy_installation_have_the_same_safe_summary(tmp_path):
    first = run_isolated(tmp_path)
    for name in (".env", "key.pem", "account.db"):
        (tmp_path / name).write_bytes(b"\xff" + CANARY.encode())
    second = run_isolated(tmp_path)
    assert first.stdout == second.stdout
    assert not first.stderr and not second.stderr
    assert CANARY not in second.stdout and str(tmp_path) not in second.stdout
    result = json.loads(second.stdout)
    assert set(result) == {"schema", "ok", "package", "python", "system", "missing", "checks"}
    assert result["schema"] == 1 and result["ok"] is True and result["missing"] == []
    assert result["system"] in {"linux", "macos", "windows", "other"}
    assert result["python"] == f"{sys.version_info.major}.{sys.version_info.minor}"
    assert re.fullmatch(r"unknown|\d+\.\d+\.\d+", result["package"])
    assert result["checks"] == dict.fromkeys(CHECKS, True)
    assert set(p.name for p in tmp_path.iterdir()) == {".env", "key.pem", "account.db"}


def test_dependency_check_covers_declared_runtime_distributions():
    from kalshi_toolbox.self_test import DEPENDENCIES

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"]
    assert set(DEPENDENCIES) == {re.split("[<=>]", name)[0] for name in project["dependencies"]}


def invoke(capsys, *flags, failed=False):
    args = cli.build_parser().parse_args(["self-test", *flags])
    if failed:
        with pytest.raises(SystemExit) as error:
            args.func(args)
        assert error.value.code == 1
    else:
        args.func(args)
    captured = capsys.readouterr()
    assert not captured.err and CANARY not in captured.out
    return captured.out


def test_human_output_explains_next_action(capsys):
    result = invoke(capsys)
    assert "Offline" in result and "PASS" in result and "demo --quiet --html" in result
    assert "live" in result
    assert "5 offline report templates" in result
    assert "pip check" not in result


def test_missing_dependency_and_bad_metadata_only_report_known_names(monkeypatch, capsys):
    from kalshi_toolbox import self_test

    def lookup(module):
        if module == "dotenv":
            raise ImportError(CANARY)
        return None if module == "json_repair" else object()

    monkeypatch.setattr(self_test, "find_spec", lookup)
    monkeypatch.setattr(self_test, "version", lambda _: "1.0.0+" + CANARY)
    result = json.loads(invoke(capsys, "--json", failed=True))
    assert result["ok"] is False and result["checks"]["dependencies"] is False
    assert result["package"] == "unknown"
    assert set(result["missing"]) == {"python-dotenv", "json-repair"}
    text = invoke(capsys, failed=True)
    assert "FAIL" in text and "pip check" in text and "python-dotenv" in text
    assert "uv pip check" in text and "same environment" in text
    assert "demo --quiet --html" not in text


@pytest.mark.parametrize("name", ["reports", "quote", "receipt", "sqlite"])
def test_failures_hide_errors_and_keep_the_other_checks(monkeypatch, capsys, name):
    from kalshi_toolbox import self_test

    def fail():
        raise OSError(CANARY)

    monkeypatch.setattr(self_test, "_" + name, fail)
    report = json.loads(invoke(capsys, "--json", failed=True))
    assert report["checks"] == {key: key != name for key in CHECKS}
    assert "FAIL" in invoke(capsys, failed=True)


def test_refuse_if_conflicting_fill_quantity_stops_being_detected(monkeypatch, capsys):
    from kalshi_toolbox.utils import direct_receipts

    verify = direct_receipts.verify_acknowledgement

    def careless(row, submitted):
        row.pop("fill_count_fp", None)
        return verify(row, submitted)

    monkeypatch.setattr(direct_receipts, "verify_acknowledgement", careless)
    assert json.loads(invoke(capsys, "--json", failed=True))["checks"]["receipt"] is False


def test_fails_if_template_is_missing_from_the_wheel(tmp_path, monkeypatch, capsys):
    from kalshi_toolbox import self_test

    monkeypatch.setattr(self_test, "files", lambda _: tmp_path)
    assert json.loads(invoke(capsys, "--json", failed=True))["checks"]["reports"] is False


def test_incomplete_account_lesson_fails_even_when_old_templates_exist(tmp_path, monkeypatch):
    from kalshi_toolbox import self_test

    for directory, filename in (
        ("data", "depth"),
        ("sim", "review"),
        ("sim", "investigation"),
        ("agent", "activity"),
        ("data", "tour"),
    ):
        dest = tmp_path / directory / (filename + ".html")
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes((ROOT / "kalshi_toolbox" / directory / dest.name).read_bytes())
    monkeypatch.setattr(self_test, "files", lambda _: tmp_path)
    assert self_test._reports()
    (tmp_path / "agent/activity.html").write_text("<html></html>")
    assert not self_test._reports()


@pytest.mark.parametrize(
    "directory,name,label",
    [
        ("data", "depth", "Order book"),
        ("sim", "review", "Replay"),
        ("sim", "investigation", "Attribution"),
        ("agent", "activity", "Account activity"),
        ("data", "tour", "Tour"),
    ],
)
@pytest.mark.parametrize("damage", ["remove hash", "hide script", "swap data", "drop file"])
def test_report_failure_names_only_the_broken_lesson(
    tmp_path, monkeypatch, capsys, directory, name, label, damage
):
    from kalshi_toolbox import self_test
    from shutil import copyfile

    for original in (ROOT / "kalshi_toolbox").glob("*/*.html"):
        dest = tmp_path / original.parent.name / original.name
        dest.parent.mkdir(exist_ok=True)
        copyfile(original, dest)
    path = tmp_path / directory / (name + ".html")
    text = path.read_text(encoding="utf-8")
    if damage == "remove hash":
        path.write_text(text.replace("__SCRIPT_HASH__", CANARY), encoding="utf-8")
    elif damage == "hide script":
        path.write_text(text.replace("<script>", "<script hidden>"), encoding="utf-8")
    elif damage == "swap data":
        token = re.search(r"__(CASE|LADDER|LESSON|REVIEW_DATA|TOUR)__", text).group()
        path.write_text(
            text.replace(token, CANARY).replace("</html>", token + "</html>"), encoding="utf-8"
        )
    else:
        path.unlink()
    monkeypatch.setattr(self_test, "files", lambda _: tmp_path)
    human = invoke(capsys, failed=True)
    assert str(tmp_path) not in human
    assert f"Check templates for {label}" in human
    assert "clean checkout" in human and "pip check" not in human
    assert "demo --quiet --html" not in human
    report = json.loads(invoke(capsys, "--json", failed=True))
    assert set(report) == {"schema", "ok", "package", "python", "system", "missing", "checks"}
    assert {k for k, v in report["checks"].items() if v is False} == {"reports"}


@pytest.mark.parametrize(
    "name,action",
    [
        ("sqlite", "SQLite support"),
        ("receipt", "order receipts"),
        ("quote", "fee estimates"),
    ],
)
def test_show_only_relevant_recovery_steps(name, action, monkeypatch, capsys):
    from kalshi_toolbox import self_test

    monkeypatch.setattr(self_test, "_" + name, lambda: False)
    human = invoke(capsys, failed=True)
    assert action in human
    assert "pip check" not in human
    assert "self-test --json" in human
    assert "logs" in human
    assert "demo --quiet --html" not in human


def test_put_runtime_repair_before_dependent_check_failures(monkeypatch, capsys):
    from kalshi_toolbox import self_test
    from collections import namedtuple
    from types import SimpleNamespace

    version = namedtuple("Version", "major minor")
    monkeypatch.setattr(
        self_test,
        "sys",
        SimpleNamespace(version_info=version(3, 11), platform="linux", flags=sys.flags),
    )
    monkeypatch.setattr(self_test, "_available", lambda _: False)
    monkeypatch.setattr(self_test, "_receipt", lambda: False)
    monkeypatch.setattr(self_test, "_quote", lambda: False)
    human = invoke(capsys, failed=True)
    assert (
        human.index("virtual environment") < human.index("pip check") < human.index("fee estimates")
    )
    assert "order receipts" in human
    assert human.count("Keep trading paused") == 1


def test_no_site_has_a_working_offline_detour_without_installing(tmp_path):
    code = """
import sys
sys.path.insert(0,sys.argv.pop(1))
from kalshi_toolbox.cli import main
main()
"""

    def call(*args):
        return subprocess.run(
            [sys.executable, "-I", "-B", "-S", "-c", code, str(ROOT), *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=15,
            env={"HOME": str(tmp_path), "PATH": os.environ.get("PATH", "")},
        )

    failed = call("self-test")
    assert failed.returncode == 1 and not failed.stderr
    assert "without -S" in failed.stdout
    assert "pip check" not in failed.stdout and "-B -S cli.py tour" in failed.stdout
    assert not list(tmp_path.iterdir())
    tour = call("tour")
    assert tour.returncode == 0
    assert (tmp_path / "data/reports/tour.html").is_file()
    assert not list(tmp_path.rglob("*.db"))


def test_do_not_suggest_the_tour_if_a_template_is_incomplete(monkeypatch, capsys):
    from kalshi_toolbox import self_test

    monkeypatch.setattr(self_test, "_available", lambda _: False)
    monkeypatch.setattr(self_test, "_reports", lambda *_: False)
    result = invoke(capsys, failed=True)
    assert "clean checkout" in result and "cli.py tour" not in result


@pytest.mark.parametrize(
    "system,prefix", [("win32", "py -"), ("darwin", "python"), ("linux", "python")]
)
def test_uses_the_same_python_minor_version_for_the_checkout_fallback(
    system, prefix, monkeypatch, capsys
):
    from kalshi_toolbox import self_test
    from types import SimpleNamespace

    monkeypatch.setattr(
        self_test,
        "sys",
        SimpleNamespace(version_info=sys.version_info, platform=system, flags=sys.flags),
    )
    monkeypatch.setattr(self_test, "_available", lambda _: False)
    result = invoke(capsys, failed=True)
    assert f"{prefix}{sys.version_info.major}.{sys.version_info.minor} -B -S cli.py tour" in result
