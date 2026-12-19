"""Use isolated directories and avoid changing the test runner's logging configuration."""

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kalshi_toolbox.utils.logging_setup import _PrivateFileHandler


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_local_logs_are_private_before_the_first_message(tmp_path):
    path = tmp_path / "latest.log"
    for existing in (False, True):
        if existing:
            path.chmod(0o644)
        handler = _PrivateFileHandler(path, mode="w")
        try:
            assert (path.stat().st_mode & 0o777) == 0o600
            handler.emit(logging.makeLogRecord({"msg": "test message"}))
        finally:
            handler.close()
        assert path.read_text() == "test message\n"


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_refuses_links_before_truncating_a_log(tmp_path, link):
    source, path = tmp_path / "unrelated", tmp_path / "latest.log"
    source.write_text("preserve this")
    if link == "symlink":
        path.symlink_to(source)
    else:
        path.hardlink_to(source)
    with pytest.raises(OSError):
        _PrivateFileHandler(path, mode="w")
    assert source.read_text() == "preserve this"


def test_traceback_does_not_display_local_variables(tmp_path):
    env = {
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
        "HOME": str(tmp_path),
        "TEST_SENTINEL": "PRIVATE-CANARY-4-2",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
from kalshi_toolbox.utils.logging_setup import setup_logging, get_trading_logger
setup_logging()
def exercise():
    confidential = os.environ["TEST_SENTINEL"]
    try:
        raise RuntimeError("expected test failure")
    except RuntimeError:
        get_trading_logger("sample").exception("failed")
exercise()
""",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    paths = list((tmp_path / "logs").glob("*.log"))
    assert len(paths) == 2
    for output in (result.stdout, *(path.read_text() for path in paths)):
        assert "RuntimeError" in output
        assert "expected test failure" not in output and env["TEST_SENTINEL"] not in output
    assert env["TEST_SENTINEL"] not in result.stderr
