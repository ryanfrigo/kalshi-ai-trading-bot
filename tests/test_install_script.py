"""install.sh: checks that need no network. The full install was run by hand on macOS
(with uv, and with neither uv nor Python 3.12) and in an ubuntu:24.04 container."""
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "install.sh"
pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX shell script")


def test_the_script_parses_as_posix_sh():
    assert subprocess.run(["sh", "-n", str(SCRIPT)], capture_output=True).returncode == 0


def test_readme_install_line_points_at_this_script_on_main():
    readme = (ROOT / "README.md").read_text()
    url = "https://raw.githubusercontent.com/ryanfrigo/kalshi-ai-trading-bot/main/install.sh"
    assert f"curl -fsSL {url} | sh" in readme
    assert url in SCRIPT.read_text()  # the usage line in the script's own header


def test_readme_distinguishes_the_downloaded_installer_from_the_preview():
    readme = (ROOT / "README.md").read_text()
    assert "(https://github.com/ryanfrigo/kalshi-ai-trading-bot/blob/main/install.sh)" in readme
    assert "](install.sh)" in readme


def test_the_script_deletes_only_its_own_unique_workspace():
    deletes = [
        line.strip()
        for line in SCRIPT.read_text().splitlines()
        if re.search(r"\brm\b", line) and not line.lstrip().startswith("#")
    ]
    assert deletes == ["""trap 'rm -rf "$WORK"' 0"""]
    text = SCRIPT.read_text()
    assert 'WORK="$(mktemp -d "$DIR/.install.XXXXXXXX")"' in text
    assert 'ARCHIVE="$WORK/source.tar.gz"' in text
    assert 'UV_SCRIPT="$WORK/uv-install.sh"' in text


def test_the_launcher_finds_its_own_folder_and_embeds_no_path():
    # A path written into the launcher broke on a relative KALSHI_BOT_DIR and on a
    # folder name with a quote or a dollar sign.
    text = SCRIPT.read_text()
    body = text.split("<<'LAUNCHER'\n", 1)[1].split("\nLAUNCHER", 1)[0]
    assert "$DIR" not in body
    assert 'HERE="$(cd "$(dirname "$0")" && pwd)"' in body
    assert 'exec "$HERE/.venv/bin/python" -I -m kalshi_toolbox.cli "$@"' in body


@pytest.mark.parametrize("kind", ["checkout", "worktree", "symlink", "dangling"])
def test_it_refuses_to_unpack_over_a_git_checkout(tmp_path, kind):
    # Runs before any download, so this needs no network.
    target = tmp_path / "bot"
    target.mkdir()
    marker = target / ".git"
    if kind == "checkout":
        marker.mkdir()
    elif kind == "worktree":
        marker.write_text("gitdir: ../repo/.git/worktrees/preview\n")
    else:
        metadata = tmp_path / "metadata"
        if kind == "symlink":
            metadata.write_text("gitdir: ../somewhere\n")
        marker.symlink_to(metadata)
    env = {
        "HOME": str(tmp_path),
        "PATH": os.environ["PATH"],
        "KALSHI_BOT_DIR": str(target),
        "KALSHI_BOT_TARBALL": "file:///nonexistent.tar.gz",
    }
    r = subprocess.run(
        ["sh", str(SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        timeout=10,
    )
    assert r.returncode == 1
    assert "is a git checkout" in r.stderr
    assert sorted(p.name for p in target.iterdir()) == [".git"]
    if kind == "worktree":
        assert marker.read_text() == "gitdir: ../repo/.git/worktrees/preview\n"
    if kind in {"symlink", "dangling"}:
        assert marker.is_symlink()


def test_a_failed_download_stops_with_a_plain_message_and_installs_nothing(tmp_path):
    env = {
        "HOME": str(tmp_path),
        "PATH": os.environ["PATH"],
        "KALSHI_BOT_TARBALL": "file:///nonexistent.tar.gz",
    }
    r = subprocess.run(
        ["sh", str(SCRIPT)], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL
    )
    assert r.returncode == 1
    assert "Install stopped: the download failed" in r.stderr
    assert not (tmp_path / "kalshi-ai-trading-bot" / ".venv").exists()
    assert not (tmp_path / "kalshi-ai-trading-bot" / "bot").exists()
