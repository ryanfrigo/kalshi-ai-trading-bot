"""`kalshi-bot setup`: key discovery, path cleanup, .env writing and the wizard flow.

Throwaway keys in tmp_path only. The connection check is a stub; no network, no real key.
"""
import os
import stat

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa
from dotenv import dotenv_values

from kalshi_toolbox import setup_wizard as sw

KEY_ID = "00000000-1111-2222-3333-444444444444"  # a made-up Key ID; secret-scan:allow


def _pem(key, fmt=serialization.PrivateFormat.PKCS8, enc=serialization.NoEncryption()):
    return key.private_bytes(serialization.Encoding.PEM, fmt, enc)


@pytest.fixture
def ed_pem():
    return _pem(ed25519.Ed25519PrivateKey.generate())


@pytest.fixture
def rsa_pem():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return _pem(key, serialization.PrivateFormat.TraditionalOpenSSL)


def _answers(*replies):
    """An `ask` stub that returns the replies in order and records the prompts."""
    queue, prompts = list(replies), []

    def ask(prompt):
        prompts.append(prompt)
        if not queue:
            raise EOFError
        return queue.pop(0)

    ask.prompts = prompts
    return ask


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


# --- key_kind -------------------------------------------------------------------------

def test_key_kind_names_both_kalshi_key_types(ed_pem, rsa_pem):
    assert sw.key_kind(ed_pem) == "Ed25519"
    assert sw.key_kind(rsa_pem) == "RSA"


def test_key_kind_rejects_what_is_not_a_usable_key():
    with pytest.raises(sw.SetupError, match="not a private key"):
        sw.key_kind(b"a952bcbe-ec3b-4b5b-b8f9-11dae589608c")
    with pytest.raises(sw.SetupError, match="neither Ed25519 nor RSA"):
        sw.key_kind(_pem(ec.generate_private_key(ec.SECP256R1())))
    locked = _pem(ed25519.Ed25519PrivateKey.generate(), enc=serialization.BestAvailableEncryption(b"pw"))
    with pytest.raises(sw.SetupError, match="password"):
        sw.key_kind(locked)


# --- find_downloaded_keys -------------------------------------------------------------

def test_find_downloaded_keys_returns_only_key_files_newest_first(tmp_path, ed_pem, rsa_pem):
    (tmp_path / "old-key.txt").write_bytes(rsa_pem)
    (tmp_path / "new-key.txt").write_bytes(ed_pem)
    os.utime(tmp_path / "old-key.txt", (1_000, 1_000))
    os.utime(tmp_path / "new-key.txt", (2_000, 2_000))
    (tmp_path / "notes.txt").write_text("shopping list")
    (tmp_path / "key.pdf").write_bytes(ed_pem)               # wrong suffix
    (tmp_path / "huge.txt").write_bytes(ed_pem + b"x" * 20_000)  # too big to be a key
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.pem").write_bytes(ed_pem)    # subfolders are not searched
    assert [p.name for p in sw.find_downloaded_keys(tmp_path)] == ["new-key.txt", "old-key.txt"]


def test_find_downloaded_keys_survives_a_missing_folder(tmp_path):
    assert sw.find_downloaded_keys(tmp_path / "absent") == []


# --- clean_path -----------------------------------------------------------------------

@pytest.mark.skipif(os.name == "nt", reason="POSIX shell quoting")
@pytest.mark.parametrize("raw", [
    "/tmp/My Keys/kalshi key.txt",          # typed with spaces
    "/tmp/My\\ Keys/kalshi\\ key.txt",      # dragged into Terminal
    "'/tmp/My Keys/kalshi key.txt'",        # dragged into iTerm
    '"/tmp/My Keys/kalshi key.txt"  ',
])
def test_clean_path_accepts_typed_quoted_and_dragged_paths(raw):
    assert str(sw.clean_path(raw)) == "/tmp/My Keys/kalshi key.txt"


def test_clean_path_expands_the_home_folder():
    assert sw.clean_path("~/Downloads/k.txt") == sw.Path.home() / "Downloads" / "k.txt"


# --- update_env -----------------------------------------------------------------------

def test_update_env_replaces_named_lines_and_keeps_the_rest(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# my notes\nKALSHI_API_KEY=your_kalshi_api_key_here\nDAILY_AI_COST_LIMIT=10\n")
    sw.update_env(env, {"KALSHI_API_KEY": KEY_ID, "KALSHI_PRIVATE_KEY_PATH": "/a/b.pem"})
    assert env.read_text() == (
        f"# my notes\nKALSHI_API_KEY={KEY_ID}\nDAILY_AI_COST_LIMIT=10\nKALSHI_PRIVATE_KEY_PATH=/a/b.pem\n"
    )
    assert _mode(env) == 0o600


@pytest.mark.parametrize("value", [
    "/Users/a b/key.pem", "/Users/it's/key.pem", "/Users/it's a/k#1.pem", 'C:\\Users\\a b\\key.pem',
    '/x/"q"/k.pem', "/x/it's \"q\"/k.pem",
])
def test_update_env_round_trips_awkward_paths_through_dotenv(tmp_path, value):
    env = tmp_path / ".env"
    sw.update_env(env, {"KALSHI_PRIVATE_KEY_PATH": value})
    assert dotenv_values(env)["KALSHI_PRIVATE_KEY_PATH"] == value


def test_update_env_drops_later_duplicates_of_a_replaced_name(tmp_path):
    # dotenv uses the last line, so a leftover duplicate would keep the old key active.
    env = tmp_path / ".env"
    env.write_text("KALSHI_API_KEY=old\nX=1\n# KALSHI_API_KEY=note\nKALSHI_API_KEY=old2\n")
    sw.update_env(env, {"KALSHI_API_KEY": KEY_ID})
    assert sw.read_env(env)["KALSHI_API_KEY"] == KEY_ID
    assert env.read_text() == f"KALSHI_API_KEY={KEY_ID}\nX=1\n# KALSHI_API_KEY=note\n"


def test_update_env_refuses_a_value_with_a_line_break(tmp_path):
    with pytest.raises(sw.SetupError):
        sw.update_env(tmp_path / ".env", {"KALSHI_API_KEY": "a\nEVIL=1"})
    assert not (tmp_path / ".env").exists()


# --- the wizard -----------------------------------------------------------------------

def test_wizard_finds_the_download_and_writes_working_config(tmp_path, ed_pem, capsys):
    root, downloads = tmp_path / "bot", tmp_path / "Downloads"
    root.mkdir(); downloads.mkdir()
    (downloads / "my-kalshi-key.txt").write_bytes(ed_pem)
    seen = {}

    def checker(api_key, key_path):
        seen.update(api_key=api_key, key_path=key_path)
        return 12.5

    code = sw.run_setup(root=root, downloads=downloads, checker=checker,
                        ask=_answers(KEY_ID, ""), ask_secret=_answers(""))
    assert code == 0
    key_path = root / "kalshi_private_key.pem"
    assert key_path.read_bytes() == ed_pem and _mode(key_path) == 0o600
    env = dotenv_values(root / ".env")
    assert env == {"KALSHI_API_KEY": KEY_ID, "KALSHI_PRIVATE_KEY_PATH": str(key_path)}
    assert _mode(root / ".env") == 0o600
    assert seen == {"api_key": KEY_ID, "key_path": key_path}
    out = capsys.readouterr().out
    assert "Connected. Account balance: $12.50" in out
    assert "Ed25519" in out
    assert (downloads / "my-kalshi-key.txt").exists()  # the download is never deleted


def test_wizard_never_prints_the_key_or_the_llm_key(tmp_path, rsa_pem, capsys):
    root, downloads = tmp_path / "bot", tmp_path / "Downloads"
    root.mkdir(); downloads.mkdir()
    (downloads / "k.txt").write_bytes(rsa_pem)
    sw.run_setup(root=root, downloads=downloads, checker=lambda *a: 0.0,
                 ask=_answers(KEY_ID, "y"), ask_secret=_answers("sk-or-test-not-real"))  # secret-scan:allow
    out = capsys.readouterr().out
    assert "sk-or-test-not-real" not in out
    assert rsa_pem.decode().splitlines()[1] not in out
    assert dotenv_values(root / ".env")["OPENROUTER_API_KEY"] == "sk-or-test-not-real"


def test_wizard_asks_for_a_path_when_nothing_is_in_downloads_and_retries_bad_input(tmp_path, ed_pem, capsys):
    root, downloads = tmp_path / "bot", tmp_path / "Downloads"
    root.mkdir(); downloads.mkdir()
    good = tmp_path / "some where" / "key.txt"
    good.parent.mkdir()
    good.write_bytes(ed_pem)
    junk = tmp_path / "junk.txt"
    junk.write_text("hello")
    ask = _answers(
        "-----BEGIN PRIVATE KEY-----",   # pasted the key where the Key ID goes
        KEY_ID,
        str(tmp_path / "absent.txt"),    # no such file
        str(junk),                       # not a key
        f"'{good}'",                     # quoted, with a space
    )
    code = sw.run_setup(root=root, downloads=downloads, checker=lambda *a: 1.0, ask=ask, ask_secret=_answers(""))
    assert code == 0
    assert (root / "kalshi_private_key.pem").read_bytes() == ed_pem
    out = capsys.readouterr().out
    assert "That is the private key" in out
    assert "There is no file at" in out
    assert "not a private key" in out
    assert "-----BEGIN" not in dotenv_values(root / ".env")["KALSHI_API_KEY"]


def test_wizard_reports_refused_keys_and_keeps_the_files(tmp_path, ed_pem, capsys):
    root = tmp_path / "bot"
    root.mkdir()
    src = tmp_path / "k.txt"
    src.write_bytes(ed_pem)

    def refuse(*a):
        raise RuntimeError("HTTP 401: authentication_error")

    code = sw.run_setup(root=root, key_id=KEY_ID, key_file=str(src), checker=refuse)
    assert code == 1
    out = capsys.readouterr().out
    assert "The connection check failed: HTTP 401" in out
    assert (root / "kalshi_private_key.pem").exists() and (root / ".env").exists()


def test_wizard_leaves_working_keys_alone_unless_told_to_replace(tmp_path, ed_pem, rsa_pem, capsys):
    root = tmp_path / "bot"
    root.mkdir()
    old = tmp_path / "old.txt"; old.write_bytes(rsa_pem)
    new = tmp_path / "new.txt"; new.write_bytes(ed_pem)
    assert sw.run_setup(root=root, key_id="aaaaaaaa-0000-0000-0000-000000000001", key_file=str(old), check=False) == 0

    # Answer "no": nothing changes, and the existing pair is the one that gets checked.
    seen = []
    code = sw.run_setup(root=root, downloads=tmp_path / "none", ask=_answers("n"),
                        checker=lambda k, p: seen.append((k, p)) or 3.0)
    assert code == 0
    assert seen == [("aaaaaaaa-0000-0000-0000-000000000001", root / "kalshi_private_key.pem")]
    assert (root / "kalshi_private_key.pem").read_bytes() == rsa_pem

    # Replace: the new key goes in and the old one is kept as a backup.
    assert sw.run_setup(root=root, key_id="bbbbbbbb-0000-0000-0000-000000000002", key_file=str(new), check=False) == 0
    assert (root / "kalshi_private_key.pem").read_bytes() == ed_pem
    assert (root / "kalshi_private_key.pem.bak").read_bytes() == rsa_pem
    assert dotenv_values(root / ".env")["KALSHI_API_KEY"] == "bbbbbbbb-0000-0000-0000-000000000002"


def test_wizard_keeps_other_env_lines_and_an_existing_llm_key(tmp_path, ed_pem):
    root, downloads = tmp_path / "bot", tmp_path / "Downloads"
    root.mkdir(); downloads.mkdir()
    (downloads / "k.txt").write_bytes(ed_pem)
    (root / ".env").write_text(
        "KALSHI_API_KEY=your_kalshi_api_key_here\nOPENROUTER_API_KEY=kept-value\nDAILY_AI_COST_LIMIT=10\n"
    )
    secret = _answers()  # must not be asked: an LLM key is already there
    assert sw.run_setup(root=root, downloads=downloads, check=False, ask=_answers(KEY_ID, "y"), ask_secret=secret) == 0
    assert secret.prompts == []
    env = dotenv_values(root / ".env")
    assert env["OPENROUTER_API_KEY"] == "kept-value" and env["DAILY_AI_COST_LIMIT"] == "10"
    assert env["KALSHI_API_KEY"] == KEY_ID


def test_wizard_without_a_terminal_says_how_to_run_it(tmp_path):
    with pytest.raises(sw.SetupError, match="run it in a terminal"):
        sw.run_setup(root=tmp_path, downloads=tmp_path / "none", ask=_answers())


def test_non_interactive_setup_rejects_a_missing_file_and_a_non_key(tmp_path):
    with pytest.raises(sw.SetupError, match="no file"):
        sw.run_setup(root=tmp_path, key_id=KEY_ID, key_file=str(tmp_path / "absent"), check=False)
    junk = tmp_path / "junk.txt"
    junk.write_text("x")
    with pytest.raises(sw.SetupError, match="not a private key"):
        sw.run_setup(root=tmp_path, key_id=KEY_ID, key_file=str(junk), check=False)
    assert not (tmp_path / ".env").exists()


def test_the_written_key_path_is_absolute_so_the_bot_runs_from_any_folder(tmp_path, ed_pem, monkeypatch):
    # The client's default key path is relative to the current folder; a relative value
    # in .env breaks every run started somewhere else ("Private key file not found").
    root = tmp_path / "bot"
    root.mkdir()
    src = tmp_path / "k.txt"; src.write_bytes(ed_pem)
    sw.run_setup(root=root, key_id=KEY_ID, key_file=str(src), check=False)
    value = dotenv_values(root / ".env")["KALSHI_PRIVATE_KEY_PATH"]
    assert os.path.isabs(value)

    from kalshi_toolbox.clients.kalshi_client import KalshiClient
    elsewhere = tmp_path / "elsewhere"; elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("KALSHI_PRIVATE_KEY_PATH", value)
    monkeypatch.delenv("KALSHI_PRIVATE_KEY", raising=False)
    client = KalshiClient(api_key=KEY_ID)
    assert client._sign_request("1", "GET", "/x")


def test_next_steps_name_the_launcher_when_install_sh_wrote_one(tmp_path, ed_pem, capsys):
    root = tmp_path / "bot-folder"
    root.mkdir()
    src = tmp_path / "k.txt"; src.write_bytes(ed_pem)
    sw.run_setup(root=root, key_id=KEY_ID, key_file=str(src), check=False)
    assert "  kalshi-bot status" in capsys.readouterr().out
    (root / "bot").write_text("#!/bin/sh\n")
    sw.run_setup(root=root, key_id=KEY_ID, key_file=str(src), check=False)
    assert f"  {root}/bot status" in capsys.readouterr().out


def test_setup_is_a_cli_command_with_the_documented_flags():
    from kalshi_toolbox import cli

    args = cli.build_parser().parse_args(["setup", "--key-id", "abc", "--key-file", "k.txt", "--no-check", "--force"])
    assert (args.key_id, args.key_file, args.no_check, args.force) == ("abc", "k.txt", True, True)
    assert args.func is cli.cmd_setup


def test_a_pasted_private_key_never_becomes_the_key_id(tmp_path, ed_pem, capsys):
    # Pasting the whole key at the Key ID prompt feeds it in line by line. The base64
    # line once passed as a Key ID: it went into .env and into a request header.
    root, downloads = tmp_path / "bot", tmp_path / "Downloads"
    root.mkdir(); downloads.mkdir()
    (downloads / "k.txt").write_bytes(ed_pem)
    pasted = ed_pem.decode().splitlines()
    assert len(pasted) == 3
    seen = []
    code = sw.run_setup(root=root, downloads=downloads, ask=_answers(*pasted, KEY_ID, "y"),
                        ask_secret=_answers(""), checker=lambda k, p: seen.append(k) or 0.0)
    assert code == 0
    assert seen == [KEY_ID]
    assert dotenv_values(root / ".env")["KALSHI_API_KEY"] == KEY_ID
    assert pasted[1] not in (root / ".env").read_text()


@pytest.mark.parametrize("bad", ["", "your_kalshi_api_key_here", "base64+like/line=", "has space"])
def test_non_interactive_setup_rejects_what_is_not_a_key_id(tmp_path, ed_pem, bad):
    src = tmp_path / "k.txt"; src.write_bytes(ed_pem)
    with pytest.raises(sw.SetupError, match="not a Key ID"):
        sw.run_setup(root=tmp_path / "bot", key_id=bad, key_file=str(src), check=False)


def test_stopping_at_a_prompt_leaves_a_working_setup_untouched(tmp_path, ed_pem, rsa_pem):
    root, downloads = tmp_path / "bot", tmp_path / "Downloads"
    root.mkdir(); downloads.mkdir()
    old = tmp_path / "old.txt"; old.write_bytes(rsa_pem)
    sw.run_setup(root=root, key_id=KEY_ID, key_file=str(old), check=False)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    (downloads / "new.txt").write_bytes(ed_pem)

    def interrupted(prompt):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        sw.run_setup(root=root, downloads=downloads, ask_secret=interrupted,
                     ask=_answers("y", "cccccccc-0000-0000-0000-000000000003", "y"))
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before


def test_secret_files_are_never_created_readable_by_others(tmp_path, ed_pem, monkeypatch):
    opened = []
    real_open = os.open

    def spy(path, flags, mode=0o777, *a, **k):
        opened.append((os.path.basename(str(path)), mode))
        return real_open(path, flags, mode, *a, **k)

    monkeypatch.setattr(sw.os, "open", spy)
    root = tmp_path / "bot"; root.mkdir()
    src = tmp_path / "k.txt"; src.write_bytes(ed_pem)
    (root / ".env").write_text("X=1\n")
    os.chmod(root / ".env", 0o644)  # an older, looser file is tightened too
    sw.run_setup(root=root, key_id=KEY_ID, key_file=str(src), check=False)
    assert ("kalshi_private_key.pem", 0o600) in opened and (".env", 0o600) in opened
    assert _mode(root / ".env") == 0o600 and _mode(root / "kalshi_private_key.pem") == 0o600


def test_a_second_replace_keeps_both_older_keys(tmp_path, ed_pem, rsa_pem):
    root = tmp_path / "bot"; root.mkdir()
    third = _pem(ed25519.Ed25519PrivateKey.generate())
    for i, pem in enumerate((rsa_pem, ed_pem, third)):
        src = tmp_path / f"k{i}.txt"; src.write_bytes(pem)
        sw.run_setup(root=root, key_id=KEY_ID, key_file=str(src), check=False)
    backups = sorted(p for p in root.iterdir() if ".bak" in p.name)
    assert sorted(b.read_bytes() for b in backups) == sorted([rsa_pem, ed_pem])
    assert all(_mode(b) == 0o600 for b in backups)
