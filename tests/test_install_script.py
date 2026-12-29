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


def test_readme_line_count_claim_matches_the_script():
    claimed = int(re.search(r"`install\.sh`\]\(install\.sh\) is (\d+) lines", (ROOT / "README.md").read_text()).group(1))
    assert claimed == len(SCRIPT.read_text().splitlines())


def test_the_script_deletes_only_its_own_download_and_venv():
    deletes = [l.strip() for l in SCRIPT.read_text().splitlines() if re.search(r"\brm\b", l) and not l.lstrip().startswith("#")]
    assert deletes == ['rm -f "$ARCHIVE"', 'rm -rf "$DIR/.venv"', 'rm -f "$UV_SCRIPT"']
    text = SCRIPT.read_text()
    assert 'ARCHIVE="$DIR/.download.tar.gz"' in text and 'UV_SCRIPT="$DIR/.uv-install.sh"' in text


def test_the_launcher_finds_its_own_folder_and_embeds_no_path():
    # A path written into the launcher broke on a relative KALSHI_BOT_DIR and on a
    # folder name with a quote or a dollar sign.
    text = SCRIPT.read_text()
    body = text.split("<<'LAUNCHER'\n", 1)[1].split("\nLAUNCHER", 1)[0]
    assert "$DIR" not in body
    assert 'HERE="$(cd "$(dirname "$0")" && pwd)"' in body
    assert 'exec "$HERE/.venv/bin/kalshi-bot" "$@"' in body


def test_it_refuses_to_unpack_over_a_git_checkout(tmp_path):
    # Runs before any download, so this needs no network.
    target = tmp_path / "bot"
    (target / ".git").mkdir(parents=True)
    env = {"HOME": str(tmp_path), "PATH": os.environ["PATH"], "KALSHI_BOT_DIR": str(target),
           "KALSHI_BOT_TARBALL": "file:///nonexistent.tar.gz"}
    r = subprocess.run(["sh", str(SCRIPT)], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert r.returncode == 1
    assert "is a git checkout" in r.stderr
    assert sorted(p.name for p in target.iterdir()) == [".git"]


def _run_installer(tmp_path, target):
    env = {"HOME": str(tmp_path), "PATH": os.environ["PATH"], "KALSHI_BOT_DIR": str(target),
           "KALSHI_BOT_TARBALL": "file:///nonexistent.tar.gz"}
    return subprocess.run(["sh", str(SCRIPT)], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)


def test_it_refuses_a_worktree_or_submodule_where_dot_git_is_a_file(tmp_path):
    target = tmp_path / "bot"
    target.mkdir()
    (target / ".git").write_text("gitdir: /elsewhere\n")
    r = _run_installer(tmp_path, target)
    assert r.returncode == 1 and "is a git checkout" in r.stderr


def test_it_refuses_a_folder_with_other_files_in_it(tmp_path):
    target = tmp_path / "bot"
    target.mkdir()
    (target / "README.md").write_text("MY NOTES")
    r = _run_installer(tmp_path, target)
    assert r.returncode == 1 and "is not empty" in r.stderr
    assert (target / "README.md").read_text() == "MY NOTES"


@pytest.mark.parametrize("name", [None, ".download.tar.gz", "kalshi_toolbox"])
def test_an_empty_interrupted_or_installed_folder_goes_on_to_the_download(tmp_path, name):
    target = tmp_path / "bot"
    target.mkdir()
    if name == "kalshi_toolbox":
        (target / name).mkdir()
        (target / ".env").write_text("X=1")
    elif name:
        (target / name).write_text("partial")
    r = _run_installer(tmp_path, target)
    assert r.returncode == 1 and "the download failed" in r.stderr


def test_a_failed_download_stops_with_a_plain_message_and_installs_nothing(tmp_path):
    env = {"HOME": str(tmp_path), "PATH": os.environ["PATH"],
           "KALSHI_BOT_TARBALL": "file:///nonexistent.tar.gz"}
    r = subprocess.run(["sh", str(SCRIPT)], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert r.returncode == 1
    assert "Install stopped: the download failed" in r.stderr
    assert not (tmp_path / "kalshi-ai-trading-bot" / ".venv").exists()
    assert not (tmp_path / "kalshi-ai-trading-bot" / "bot").exists()
