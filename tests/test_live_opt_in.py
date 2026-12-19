"""Rehearse test selection only in a standalone project with one harmless marker."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

GUARD = Path(__file__).with_name("conftest.py")
# Never delegate to pytest on the real test directory with live settings.
DUMMY = """
import os
from pathlib import Path
import dotenv
import pytest

# Disable project-specific fixtures. This process needs no bot modules.
@pytest.fixture
def _governor_defaults_in_tmp():
    pass

@pytest.fixture
def _sample_category_seed():
    pass

dotenv.load_dotenv(Path(__file__).with_name('sentinel.env'))
Path('loaded').write_text(os.environ.get('ONLY_A_SENTINEL', 'blocked'))

@pytest.fixture
def synthetic_account():
    Path("setup_started").write_text("stub")

@pytest.mark.live
def test_sample(synthetic_account):
    Path('ran').write_text('stub')

def test_regular():
    Path('offline').write_text('stub')
"""


@pytest.mark.parametrize(
    "flag, args, inherited, allowed",
    [
        ("", [], "", False),
        ("1", [], "", False),
        ("yes", [], "", False),
        ("1", ["test_sample.py::test_sample"], "", False),
        ("1", ["-k", "sample"], "", False),
        ("1", ["-m", "live or not live"], "", False),
        ("1", ["-m", "not live"], "", False),
        ("1", ["-m", "live", "--collect-only"], "", False),
        ("1", ["-m", "live", "--setup-plan"], "", False),
        ("1", ["-m", "live", "--setup-only"], "", False),
        ("", ["-p", "no:skipping"], "", False),
        ("1", [], "-m live", False),
        ("1", [], "ini", False),
        ("", ["-m", "live"], "", False),
        ("0", ["-m", "live"], "", False),
        ("yes", ["-m", "live"], "", False),
        ("1", ["-m", "live"], "", True),
    ],
)
def test_opt_ins_are_independent_and_must_be_explicit(tmp_path, flag, args, inherited, allowed):
    (tmp_path / "test_sample.py").write_text(DUMMY)
    (tmp_path / "sentinel.env").write_text("ONLY_A_SENTINEL=loaded\n")
    (tmp_path / "conftest.py").write_text(GUARD.read_text())
    config = "[pytest]\nmarkers = live: synthetic\n"
    if inherited == "ini":
        config += "addopts = -m live\n"
    (tmp_path / "pytest.ini").write_text(config)
    env = {
        k: v
        for k, v in os.environ.items()
        if k in {"SYSTEMROOT", "SystemRoot", "WINDIR", "PATH", "TEMP", "TMP", "TMPDIR"}
    }
    env.update(
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        RUN_LIVE_TESTS=flag,
    )
    if inherited and inherited != "ini":
        env["PYTEST_ADDOPTS"] = inherited
    result = subprocess.run(
        [sys.executable, "-I", "-m", "pytest", "-q", "-c", "pytest.ini", "--confcutdir=.", *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=25,
        stdin=subprocess.DEVNULL,
    )
    assert result.returncode == 0, result.stdout[-700:]
    assert (tmp_path / "setup_started").exists() is allowed
    assert (tmp_path / "ran").exists() is allowed
    assert (tmp_path / "loaded").read_text() == ("loaded" if allowed else "blocked")
    if not args and not inherited:
        assert (tmp_path / "offline").exists()


@pytest.mark.parametrize(
    "name",
    [
        "test_direct_order_placement.py",
        "test_live_order_execution.py",
        "test_real_order_placement.py",
    ],
)
def test_order_tests_stop_before_imports_when_run_as_scripts(name):
    # Inspect the first statement. Never execute a legacy trading script to
    # check that it no longer submits orders.
    import ast

    tree = ast.parse(GUARD.with_name(name).read_text())
    assert ast.get_docstring(tree)
    guard = tree.body[1]
    assert isinstance(guard, ast.If)
    assert ast.unparse(guard.test) == "__name__ == '__main__'"
    assert len(guard.body) == 1
    refusal = guard.body[0]
    assert isinstance(refusal, ast.Raise)
    assert isinstance(refusal.exc, ast.Call) and ast.unparse(refusal.exc.func) == "SystemExit"
    assert isinstance(refusal.exc.args[0], ast.Constant)
    assert "asyncio.run(" not in ast.unparse(tree)
