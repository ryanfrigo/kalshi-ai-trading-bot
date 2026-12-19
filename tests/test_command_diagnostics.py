"""Real CLI logging in a subprocess, with no account, provider, or network."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def sandbox(tmp_path, code):
    return subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=tmp_path,
        env={"PYTHONPATH": str(Path(__file__).resolve().parents[1]), "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )


@pytest.mark.parametrize("existing", [False, True])
def test_dry_policy_command_never_opens_the_bot_log_and_warnings_stay_off_stdout(
    tmp_path, existing
):
    log = tmp_path / "logs" / "latest.log"
    if existing:
        log.parent.mkdir()
        log.write_text("keep me")
    before = set(tmp_path.rglob("*"))
    result = sandbox(
        tmp_path,
        """
from kalshi_toolbox import cli
from kalshi_toolbox.clients import kalshi_client
from kalshi_toolbox.utils.logging_setup import get_trading_logger
import sys
class Fake:
    async def _make_authenticated_request(self, method, path, **kwargs):
        assert method=='GET'
        get_trading_logger('fixture').warning('private-payload',body='private-field')
        return {'settlements':[],'cursor':''}
    async def close(self): pass
kalshi_client.KalshiClient=Fake
sys.argv=['kalshi-bot','improve','--dry','--json']
cli.main()
""",
    )
    assert set(tmp_path.rglob("*")) == before
    if existing:
        assert log.read_text() == "keep me"
    assert json.loads(result.stdout)["dry"] is True
    assert "WARNING" in result.stderr
    assert "private-" not in result.stdout + result.stderr


@pytest.mark.parametrize("files", [False, True])
def test_neither_formatter_serializes_raw_data_caller_paths_or_tracebacks(tmp_path, files):
    result = sandbox(
        tmp_path,
        f"""
from kalshi_toolbox.utils.logging_setup import setup_logging, get_trading_logger
import logging
setup_logging('DEBUG',write_files={files})
l=get_trading_logger('private-logger')
l.warning('private-message', field='private-field')
l.warning('private-value=%s','private-arg')
l.warning('API request failed without retry', error='private-error')
l.info('Paper preview saved. No order or fill recorded.', ticker='private-ticker')
logging.getLogger('private-external').warning('private-http-url')
try:
    raise RuntimeError('private-error-body')
except RuntimeError:
    l.exception('private-exception')
""",
    )
    logs = list((tmp_path / "logs").glob("*.log"))
    assert len(logs) == (2 if files else 0)
    for output in [result.stdout if files else result.stderr, *(p.read_text() for p in logs)]:
        assert "WARNING" in output and "ERROR" in output
        assert "RuntimeError" in output
        assert "API request failed without retry" in output
        assert "Paper preview saved" in output
        assert "private-" not in output
        assert "Traceback" not in output
        assert str(tmp_path) not in output
    assert "private-" not in result.stdout + result.stderr
    if not files:
        assert not result.stdout and not (tmp_path / "logs").exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_logging_wont_write_through_a_linked_directory(tmp_path):
    dest = tmp_path / "separate"
    dest.mkdir()
    (tmp_path / "logs").symlink_to(dest, target_is_directory=True)
    result = sandbox(
        tmp_path,
        """
from kalshi_toolbox.utils.logging_setup import setup_logging
try:
    setup_logging()
except OSError:
    print('declined')
""",
    )
    assert "declined" in result.stdout and not list(dest.iterdir())
