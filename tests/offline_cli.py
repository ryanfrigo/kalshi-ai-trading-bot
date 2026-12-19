"""Run an offline CLI route without site packages, credentials, sockets or writes."""
import os
from pathlib import Path
import subprocess
import sys

from kalshi_toolbox import cli


def offline_cli(tmp_path, *args, code=0, export=False):
    # No site packages, API client, credentials, sockets or config.
    # Permit opt-in export only inside the temporary working directory.
    entry = Path(cli.__file__).resolve().parents[1]
    script = """
import os, sys
sys.path.insert(0, sys.argv.pop(1))
allow_export = sys.argv.pop(1) == "export"
def guard(event, args):
    if event.startswith('socket.') or event in ('subprocess.Popen', 'os.system'):
        raise AssertionError(event)
    if event == 'open':
        file = str(args[0])
        if file.endswith('.env'):
            raise AssertionError('unexpected file access')
        if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            if file == os.devnull or isinstance(args[0], int):
                return
            if not allow_export or not os.path.realpath(file).startswith(os.getcwd() + os.sep):
                raise AssertionError('unexpected write')
sys.addaudithook(guard)
from kalshi_toolbox.cli import main
try:
    main()
finally:
    assert 'kalshi_toolbox.clients.kalshi_client' not in sys.modules
    assert 'kalshi_toolbox.config.settings' not in sys.modules
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-S",
            "-c",
            script,
            str(entry),
            "export" if export else "check",
            *args,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
        env={"PATH": os.defpath, "HOME": str(tmp_path)},
    )
    assert result.returncode == code, result.stderr
    assert not result.stderr
    return result.stdout
