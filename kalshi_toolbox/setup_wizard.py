"""``kalshi-bot setup``: put a Kalshi key pair in place and check that it works.

The command asks for the Key ID, finds the private key file that Kalshi downloaded,
copies it next to the bot, writes ``.env`` and makes one read-only call to Kalshi.
It places no orders.
"""
from __future__ import annotations

import asyncio
import contextlib
import getpass
import os
import re
import shlex
import time
from pathlib import Path
from typing import Callable, Optional

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey

KEYS_PAGE = "https://kalshi.com/account/profile"
SIGNUP_PAGE = "https://kalshi.com/r/2305673f-4084-4dfe-b20a-c24d8979d4f6?utm_campaign=referral&utm_medium=hub_card"
KEY_FILE_NAME = "kalshi_private_key.pem"
KEY_SUFFIXES = {".txt", ".pem", ".key"}
MAX_KEY_BYTES = 10_000
PLACEHOLDERS = {"", "your_kalshi_api_key_here", "your_openrouter_api_key_here"}
# A Kalshi Key ID is a UUID. Hex digits and dashes only, so no line of a pasted
# private key (base64) can pass as one and end up in .env or in a request header.
KEY_ID_SHAPE = re.compile(r"[0-9a-fA-F-]{8,64}")
KEY_ID_EXAMPLE = "a952bcbe-ec3b-4b5b-b8f9-11dae589608c"


class SetupError(Exception):
    """A problem the user can fix; the message is shown as it is."""


def project_root() -> Path:
    """The checkout when the bot runs from one, else the current folder."""
    pkg_parent = Path(__file__).resolve().parent.parent
    return pkg_parent if (pkg_parent / "pyproject.toml").exists() else Path.cwd()


def key_kind(pem: bytes) -> str:
    """``"Ed25519"`` or ``"RSA"`` for a usable Kalshi private key; raise ``SetupError`` otherwise."""
    try:
        key = serialization.load_pem_private_key(pem, password=None)
    except TypeError:
        raise SetupError("This key file is protected by a password. Kalshi key files have none.")
    except Exception:
        raise SetupError(
            "This file is not a private key. A Kalshi key file starts with a line like "
            "-----BEGIN PRIVATE KEY-----."
        )
    if isinstance(key, Ed25519PrivateKey):
        return "Ed25519"
    if isinstance(key, RSAPrivateKey):
        return "RSA"
    raise SetupError("This key is neither Ed25519 nor RSA, and Kalshi accepts only those two.")


def find_downloaded_keys(folder: Path, limit: int = 3) -> list[Path]:
    """Private key files in ``folder`` (not its subfolders), newest first."""
    found: list[tuple[float, Path]] = []
    try:
        entries = list(folder.iterdir())
    except OSError:
        return []
    for path in entries:
        try:
            if path.suffix.lower() not in KEY_SUFFIXES or not path.is_file():
                continue
            stat = path.stat()
            if stat.st_size > MAX_KEY_BYTES:
                continue
            key_kind(path.read_bytes())
        except (OSError, SetupError):
            continue
        found.append((stat.st_mtime, path))
    return [p for _, p in sorted(found, reverse=True)[:limit]]


def clean_path(raw: str) -> Path:
    """A typed, pasted or dragged-in path: quotes and shell escapes removed, ``~`` expanded."""
    raw = raw.strip()
    if os.name == "nt":
        raw = raw.strip('"').strip("'")
    else:
        try:
            parts = shlex.split(raw)
        except ValueError:
            parts = []
        if len(parts) == 1:
            raw = parts[0]
    return Path(raw).expanduser()


def _env_line(name: str, value: str) -> str:
    if "\n" in value or "\r" in value:
        raise SetupError(f"{name} holds a line break, and a .env value is one line.")
    if "'" in value:
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'{name}="{escaped}"'
    if any(c in value for c in ' \t#"'):
        return f"{name}='{value}'"
    return f"{name}={value}"


def read_env(env_path: Path) -> dict[str, str]:
    """The values in ``env_path`` (empty when the file is absent)."""
    from dotenv import dotenv_values

    if not env_path.exists():
        return {}
    return {k: v or "" for k, v in dotenv_values(env_path).items()}


def update_env(env_path: Path, values: dict[str, str]) -> None:
    """Set ``values`` in ``env_path``; every other line stays as it is. The file is owner-only."""
    lines = env_path.read_text().splitlines() if env_path.exists() else []
    remaining = dict(values)
    out = []
    for line in lines:
        name = line.split("=", 1)[0].strip()
        if "=" in line and name in remaining:
            out.append(_env_line(name, remaining.pop(name)))
        else:
            out.append(line)
    out.extend(_env_line(name, value) for name, value in remaining.items())
    _write_private(env_path, ("\n".join(out) + "\n").encode())


def _write_private(path: Path, data: bytes) -> None:
    """Write ``data`` to a file that only its owner can read, at no moment more open than that."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)  # an existing file keeps its old mode through O_CREAT
        os.write(fd, data)
    finally:
        os.close(fd)


def install_key(source: Path, root: Path) -> Path:
    """Copy the key file to ``root``; an older, different key is kept as a ``.bak`` file."""
    pem = source.read_bytes()
    key_kind(pem)
    target = root / KEY_FILE_NAME
    if target.exists() and target.read_bytes() != pem:
        backup = root / (KEY_FILE_NAME + ".bak")
        if backup.exists():  # never overwrite an earlier backup
            backup = root / f"{KEY_FILE_NAME}.bak.{int(time.time())}"
        _write_private(backup, target.read_bytes())
    _write_private(target, pem)
    return target


async def _fetch_balance(api_key: str, key_path: Path) -> dict:
    from kalshi_toolbox.clients.kalshi_client import KalshiClient

    client = KalshiClient(api_key=api_key, private_key_path=str(key_path), max_retries=2)
    try:
        return await client.get_balance()
    finally:
        await client.close()


def check_connection(api_key: str, key_path: Path) -> float:
    """Account balance in dollars from one read-only call. Raises on any failure."""
    os.environ["KALSHI_API_KEY"] = api_key
    # The client logs each request to the terminal; the wizard reports the result itself.
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
        response = asyncio.run(_fetch_balance(api_key, key_path))
    return response.get("balance", 0) / 100.0


def _age(path: Path) -> str:
    minutes = int((time.time() - path.stat().st_mtime) // 60)
    if minutes < 60:
        return f"{minutes} min ago"
    if minutes < 48 * 60:
        return f"{minutes // 60} h ago"
    return f"{minutes // (24 * 60)} days ago"


def _ask(ask: Callable[[str], str], prompt: str) -> str:
    try:
        return ask(prompt).strip()
    except EOFError:
        raise SetupError(
            "Setup needs your answers, so run it in a terminal: kalshi-bot setup\n"
            "  (or pass --key-id and --key-file)."
        )


def _choose_key_file(ask: Callable[[str], str], downloads: Path) -> Path:
    for candidate in find_downloaded_keys(downloads):
        answer = _ask(ask, f"  Found {candidate.name} in {downloads.name}, saved {_age(candidate)}. Use it? [Y/n] ")
        if answer.lower() in ("", "y", "yes"):
            return candidate
    print("  Drag the key file into this window, or type its path, then press Enter.")
    while True:
        raw = _ask(ask, "  Key file: ")
        if not raw:
            continue
        path = clean_path(raw)
        try:
            if not path.is_file():
                print(f"  There is no file at {path}. Try again.")
                continue
            key_kind(path.read_bytes())
            return path
        except SetupError as exc:
            print(f"  {exc} Try again.")
        except OSError as exc:
            print(f"  That file can't be read ({exc.strerror or exc}). Try again.")


def run_setup(
    *,
    root: Optional[Path] = None,
    key_id: Optional[str] = None,
    key_file: Optional[str] = None,
    check: bool = True,
    force: bool = False,
    ask: Callable[[str], str] = input,
    ask_secret: Callable[[str], str] = getpass.getpass,
    downloads: Optional[Path] = None,
    checker: Callable[[str, Path], float] = check_connection,
) -> int:
    """Run the wizard. Returns a process exit code (0 when the keys are in place and work)."""
    root = root or project_root()
    env_path = root / ".env"
    env = read_env(env_path)
    interactive = key_id is None or key_file is None

    print()
    print("Kalshi bot setup")
    print(f"  Keys are saved in {_short(root)}. Nothing is sent anywhere but Kalshi.")
    print()

    current_id = env.get("KALSHI_API_KEY", "")
    current_key = Path(env.get("KALSHI_PRIVATE_KEY_PATH") or root / KEY_FILE_NAME)
    if not current_key.is_absolute():
        current_key = root / current_key
    already = current_id not in PLACEHOLDERS and current_key.is_file()

    if already and not force and interactive:
        print("  A Key ID and a private key are already set up here.")
        if _ask(ask, "  Replace them? [y/N] ").lower() not in ("y", "yes"):
            return _finish(current_id, current_key, check, checker, root)
        print()

    if key_id is None:
        print("Step 1 of 3: create an API key")
        print("  No Kalshi account yet? Open one first. This is the author's referral link, and")
        print("  Kalshi may pay the author a bonus if you use it; kalshi.com works the same without it.")
        print(f"    {SIGNUP_PAGE}")
        print()
        print(f"  1. Open {KEYS_PAGE} and sign in.")
        print('  2. In "API Keys" click "Create New API Key".')
        print("  3. Kalshi shows a Key ID and downloads a private key file. Kalshi shows")
        print("     the private key one time only, so keep that file.")
        print()
        while True:
            key_id = _ask(ask, "  Paste the Key ID: ")
            if KEY_ID_SHAPE.fullmatch(key_id):
                break
            if "BEGIN" in key_id or "PRIVATE KEY" in key_id:
                print("  That is the private key. The Key ID is the short code above it.")
            elif key_id:
                print(f"  A Key ID looks like {KEY_ID_EXAMPLE}. Try again.")
        print()
    key_id = key_id.strip()
    if not KEY_ID_SHAPE.fullmatch(key_id):
        raise SetupError(f"That is not a Key ID. A Key ID looks like {KEY_ID_EXAMPLE}.")

    if key_file is None:
        print("Step 2 of 3: the private key file")
        source = _choose_key_file(ask, downloads or Path.home() / "Downloads")
        print()
    else:
        source = clean_path(key_file)
        if not source.is_file():
            raise SetupError(f"There is no file at {source}.")

    kind = key_kind(source.read_bytes())
    key_path = root / KEY_FILE_NAME
    values = {"KALSHI_API_KEY": key_id, "KALSHI_PRIVATE_KEY_PATH": str(key_path)}

    if interactive and env.get("OPENROUTER_API_KEY", "") in PLACEHOLDERS:
        print("Step 3 of 3: an OpenRouter key (optional)")
        print("  Only the LLM strategy needs one (https://openrouter.ai/keys).")
        llm_key = _ask(ask_secret, "  Paste it (the text stays hidden), or press Enter to skip: ")
        if llm_key:
            values["OPENROUTER_API_KEY"] = llm_key
        print()

    # Both files change together, after the last question: stopping the wizard at a
    # prompt leaves an earlier working setup exactly as it was.
    install_key(source, root)
    update_env(env_path, values)
    print(f"  Saved the {kind} key as {key_path.name} and the Key ID in .env (both readable by you only).")
    if source.resolve() != key_path.resolve():
        print(f"  The bot uses its own copy, so {_short(source)} is no longer needed.")
    return _finish(key_id, key_path, check, checker, root)


def _short(path: Path) -> str:
    """``path`` with the home folder written as ``~``."""
    try:
        return "~/" + str(path.relative_to(Path.home()))
    except ValueError:
        return str(path)


def _finish(
    api_key: str, key_path: Path, check: bool, checker: Callable[[str, Path], float], root: Path
) -> int:
    # install.sh writes a `bot` launcher; a pip install has the `kalshi-bot` command.
    cmd = _short(root / "bot") if (root / "bot").is_file() else "kalshi-bot"
    if check:
        print("  Checking the connection to Kalshi (read-only)...")
        try:
            balance = checker(api_key, key_path)
        except Exception as exc:
            print()
            print(f"  The connection check failed: {exc}")
            print("  With no 401 in that message, check your internet connection and run setup again.")
            print("  A 401 means Kalshi refused the keys. The usual causes:")
            print("    - the Key ID does not belong to this private key file")
            print("    - the key was made on demo.kalshi.co; the bot talks to kalshi.com")
            print("    - the key was deleted on Kalshi")
            print(f"  Your files are saved. Run `{cmd} setup` again to replace them.")
            return 1
        print(f"  Connected. Account balance: ${balance:,.2f}")
    print()
    print("Next (none of these places an order):")
    print(f"  {cmd} status                    your balance and positions")
    print(f"  {cmd} run --safe-compounder     the maths-only strategy, dry run")
    print(f"  {cmd} run                       the LLM strategy, paper mode (needs OpenRouter)")
    return 0


def cmd_setup(args) -> None:
    import sys

    try:
        code = run_setup(
            key_id=args.key_id, key_file=args.key_file, check=not args.no_check, force=args.force
        )
    except SetupError as exc:
        print(f"\n  {exc}")
        code = 1
    except KeyboardInterrupt:
        print("\n  Stopped.")
        code = 130
    if code:
        sys.exit(code)
