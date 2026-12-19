"""Exercise fresh and repeat installs with isolated homes, local archives and a fake uv."""
import io
import os
from pathlib import Path
import subprocess
import tarfile

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "install.sh"
pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX shell script")
PROJECT = '[project]\nname = "kalshi-ai-trading-bot"\n'
SOURCE = {"pyproject.toml": PROJECT, "kalshi_toolbox/__init__.py": "# installed\n"}


def write_archive(tmp_path, files):
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, text in files.items():
            info = tarfile.TarInfo("release/" + name)
            if text is None:
                info.type = tarfile.SYMTYPE
                info.linkname = "pyproject.toml"
                tar.addfile(info)
            else:
                data = text.encode()
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return archive


def executable(path, script):
    path.write_text("#!/bin/sh\nset -eu\n" + script)
    path.chmod(0o700)


@pytest.fixture
def install(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    # No dependency downloads, package builds, prompts or actual account setup.
    executable(
        tools / "uv",
        """
echo "$1" >> "$HOME/calls"
case "$1" in
    venv)
        for dest do :; done
        mkdir -p "$dest/bin"
        echo "home = synthetic" > "$dest/pyvenv.cfg"
        cat > "$dest/bin/python" <<'PYTHON'
#!/bin/sh
if [ "$1 $2 $3" = '-I -m kalshi_toolbox.cli' ]; then
    shift 3
    pwd
    printf 'arg=%s\\n' "$@"
fi
exit 0
PYTHON
        chmod +x "$dest/bin/python"
        ;;
    pip)
        for dest do :; done
        # A generated shell wrapper may expand dollar signs in an install path.
        printf '#!/bin/sh\\nexit 84\\n' > "$dest/.venv/bin/kalshi-bot"
        chmod +x "$dest/.venv/bin/kalshi-bot"
        ;;
    *) exit 25 ;;
esac
""",
    )

    def run(dest, files=SOURCE, *, answer=None):
        env = {
            "HOME": str(tmp_path),
            "PATH": f"{tools}:/bin:/usr/bin",
            "KALSHI_BOT_DIR": str(dest),
            "KALSHI_BOT_TARBALL": write_archive(tmp_path, files).as_uri(),
            "UV_OFFLINE": "1",
            "PIP_NO_INDEX": "1",
        }
        script = SCRIPT
        if answer is not None:
            # Emulate a terminal from a regular file. A real tty depends on the
            # host and can block a noninteractive test runner.
            script = tmp_path / "simulate-terminal.sh"
            lines = SCRIPT.read_text().splitlines(keepends=True)
            detection = next(i for i, line in enumerate(lines) if line.startswith("if [ -t 0 ]"))
            lines[detection] = 'TTY="$HOME/answer"\n'
            script.write_text("".join(lines))
            (tmp_path / "answer").write_bytes(answer + b"\n")
        return subprocess.run(
            ["/bin/sh", str(script)],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            timeout=12,
        )

    return run


def test_update_preserves_personal_files_and_launcher_handles_spaces(tmp_path, install):
    target = tmp_path / "this week's $1"
    target.mkdir()
    saved = [".env", "kalshi_private_key.pem", "data/old.db", ".download.tar.gz", ".uv-install.sh"]
    for name in saved:
        file = target / name
        file.parent.mkdir(exist_ok=True)
        file.write_text("unchanged")
    for revision in ("old", "new"):
        result = install(target.name, {**SOURCE, "README.md": revision})
        assert result.returncode == 0, result.stderr
        assert (target / "README.md").read_text() == revision
        assert all((target / name).read_text() == "unchanged" for name in saved)
        assert not list(target.glob(".install.*"))
        launcher = subprocess.run(
            [str(target / "bot"), "two words", "--demo"],
            env={"PATH": "/bin:/usr/bin"},
            cwd=tmp_path,
            capture_output=True,
            check=True,
            text=True,
            timeout=5,
        )
        folder, *args = launcher.stdout.splitlines()
        assert Path(folder).samefile(target)
        assert args == ["arg=two words", "arg=--demo"]


@pytest.mark.parametrize(
    "where", ["folder", "bot", ".venv", "pyproject.toml", "kalshi_toolbox", "nested", "hardlink"]
)
def test_update_cannot_redirect_writes_through_existing_links(tmp_path, install, where):
    target = tmp_path / "bot"
    outside = tmp_path / "separate"
    outside.mkdir()
    marker = outside / "keep"
    marker.write_text("unchanged")
    if where == "folder":
        target.symlink_to(outside)
    else:
        target.mkdir()
        if where in {"nested", "hardlink"}:
            package = target / "kalshi_toolbox"
            package.mkdir()
            destination = package / "__init__.py"
            if where == "nested":
                destination.symlink_to(marker)
            else:
                destination.hardlink_to(marker)
        else:
            (target / where).symlink_to(outside if where in {".venv", "kalshi_toolbox"} else marker)
    result = install(str(target) + "/")
    assert result.returncode == 1 and "Install stopped" in result.stderr
    assert marker.read_text() == "unchanged"
    assert list(outside.iterdir()) == [marker]
    assert not (tmp_path / "calls").exists()
    assert not list(target.glob(".install.*"))


@pytest.mark.parametrize(
    "bad",
    [
        {"README.md": "other"},
        {**SOURCE, "pyproject.toml": '[project]\nname = "other"\n'},
        {**SOURCE, "kalshi_toolbox/moved": None},
        *[
            {**SOURCE, name: "wrong"}
            for name in [
                ".env",
                "data/old.db",
                "logs/log",
                ".git/config",
                ".venv/cfg",
                "key.pem",
                "bot",
            ]
        ],
    ],
)
def test_invalid_update_cannot_pass_on_a_previous_installs_metadata(tmp_path, install, bad):
    target = tmp_path / "bot"
    target.mkdir()
    (target / "pyproject.toml").write_text(PROJECT)
    (target / "README.md").write_text("original")
    result = install(target, bad)
    assert result.returncode == 1 and "Install stopped" in result.stderr
    assert (target / "README.md").read_text() == "original"
    assert (target / "pyproject.toml").read_text() == PROJECT
    assert sorted(p.name for p in target.iterdir()) == ["README.md", "pyproject.toml"]
    assert not (tmp_path / "calls").exists()


def test_a_reinstall_uses_the_existing_environment_without_recreating_it(tmp_path, install):
    target = tmp_path / "bot"
    assert install(target).returncode == 0
    sentinel = target / ".venv/keep"
    sentinel.write_text("unchanged")
    result = install(target)
    assert result.returncode == 0, result.stderr
    assert sentinel.read_text() == "unchanged"
    assert (tmp_path / "calls").read_text().splitlines() == ["venv", "pip", "pip"]


@pytest.mark.parametrize(
    "state", ["owned-by-another-project", "not-a-venv", "incomplete", "wrong-prefix", "bin-link"]
)
def test_stop_before_copying_over_a_broken_or_unrelated_environment(tmp_path, install, state):
    target = tmp_path / "bot"
    venv = target / ".venv"
    venv.mkdir(parents=True)
    sentinel = venv / "keep"
    sentinel.write_text("unchanged")
    if state != "owned-by-another-project":
        for name, content in SOURCE.items():
            path = target / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(content)
    if state != "not-a-venv":
        (venv / "pyvenv.cfg").write_text("home = synthetic")
    if state == "bin-link":
        outside = tmp_path / "separate"
        outside.mkdir()
        (venv / "bin").symlink_to(outside)
    else:
        (venv / "bin").mkdir()
    if state != "incomplete":
        executable(venv / "bin/python", "exit 1" if state == "wrong-prefix" else "exit 0")
    result = install(target, {**SOURCE, "README.md": "new"})
    assert result.returncode == 1 and "Install stopped" in result.stderr
    assert sentinel.read_text() == "unchanged"
    assert not (target / "README.md").exists()
    assert not (tmp_path / "calls").exists()


def test_failure_to_make_a_fresh_venv_does_not_change_existing_source(tmp_path, install):
    target = tmp_path / "bot"
    (target / "kalshi_toolbox").mkdir(parents=True)
    for name, content in SOURCE.items():
        (target / name).write_text(content)
    executable(tmp_path / "tools/uv", "exit 77")
    result = install(target, {**SOURCE, "README.md": "new"})
    assert result.returncode == 1
    assert not (target / "README.md").exists()
    assert not (target / "bot").exists()
    assert not list(target.glob(".install.*"))


@pytest.mark.parametrize("answer, connect", [(b"", False), (b"n", False), (b"yes", True)])
def test_prompts_require_explicit_consent_to_start_the_setup_wizard(
    tmp_path, install, answer, connect
):
    result = install(tmp_path / "bot", answer=answer)
    assert result.returncode == 0, result.stderr
    assert "Connect your Kalshi account now?" in result.stdout
    assert ("arg=setup" in result.stdout) == connect


@pytest.mark.parametrize("name", [".ENV", "DATA/file", "Example.PEM", "Bot"])
def test_reserved_names_also_checked_for_case_insensitive_filesystems(tmp_path, install, name):
    result = install(tmp_path / "bot", {**SOURCE, name: "wrong"})
    assert result.returncode == 1 and "reserved" in result.stderr
    assert not (tmp_path / "calls").exists()


def test_home_is_never_an_installation_folder(tmp_path, install):
    result = install(tmp_path)
    assert result.returncode == 1 and "separate folder" in result.stderr
    assert not (tmp_path / "calls").exists()
    assert not (tmp_path / "pyproject.toml").exists()


def test_do_not_normalize_a_newline_into_a_different_folder(tmp_path, install):
    original = tmp_path / "bot"
    original.mkdir()
    result = install(tmp_path / "bot\n")
    assert result.returncode == 1 and "Install stopped" in result.stderr
    assert not list(original.iterdir())
