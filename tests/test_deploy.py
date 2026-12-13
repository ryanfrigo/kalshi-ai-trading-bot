"""The container deploy: key from the environment, a dry default, and no secrets in the image."""
import os
import stat
import subprocess
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from kalshi_toolbox.clients import kalshi_client
from kalshi_toolbox.clients.kalshi_client import KalshiAPIError, KalshiClient, read_private_key_pem

ROOT = Path(__file__).resolve().parent.parent


def make_pem() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    ).decode()


@pytest.fixture(scope="module")
def pem():
    return make_pem()


def test_key_file_wins_over_the_environment(tmp_path, monkeypatch, pem):
    path = tmp_path / "key.pem"
    path.write_text(pem)
    monkeypatch.setenv("KALSHI_PRIVATE_KEY", "not a key")
    assert read_private_key_pem(str(path)) == pem.encode()


@pytest.mark.parametrize("form", ["multiline", "escaped", "padded"])
def test_key_comes_from_the_environment_when_there_is_no_file(tmp_path, monkeypatch, pem, form):
    value = {"multiline": pem, "escaped": pem.strip().replace("\n", "\\n"), "padded": f"\n  {pem}\n"}[form]
    monkeypatch.setenv("KALSHI_PRIVATE_KEY", value)
    loaded = read_private_key_pem(str(tmp_path / "missing.pem"))
    assert serialization.load_pem_private_key(loaded, password=None).key_size == 2048


def test_no_file_and_no_variable_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("KALSHI_PRIVATE_KEY", raising=False)
    with pytest.raises(FileNotFoundError, match="KALSHI_PRIVATE_KEY is not set"):
        read_private_key_pem(str(tmp_path / "missing.pem"))
    with pytest.raises(KalshiAPIError, match="Private key file not found"):
        KalshiClient(api_key="k", private_key_path=str(tmp_path / "missing.pem"))


async def test_rest_and_websocket_clients_sign_with_a_key_from_the_environment(tmp_path, monkeypatch, pem):
    from kalshi_toolbox.clients.kalshi_ws import KalshiWebSocket

    monkeypatch.setenv("KALSHI_PRIVATE_KEY", pem.strip().replace("\n", "\\n"))
    missing = str(tmp_path / "missing.pem")
    client = KalshiClient(api_key="k", private_key_path=missing)
    try:
        assert client._sign_request("1700000000000", "GET", "/trade-api/v2/portfolio/balance")
    finally:
        await client.close()
    ws = KalshiWebSocket(api_key="k", private_key_path=missing, publish_to_event_bus=False)
    assert ws._sign("1700000000000", "GET", "/trade-api/ws/v2")


def test_the_variable_name_is_the_one_the_blueprint_and_readme_use():
    assert kalshi_client.PRIVATE_KEY_ENV == "KALSHI_PRIVATE_KEY"
    assert "KALSHI_PRIVATE_KEY " in (ROOT / "render.yaml").read_text()
    assert "`KALSHI_PRIVATE_KEY`" in (ROOT / "README.md").read_text()


# --- the entry script -------------------------------------------------------

def run_start(tmp_path, env):
    """Run deploy/docker/start.sh with stub commands; the stub `sleep` ends the loop."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.log"
    stubs = {
        "kalshi-bot": f'echo "kalshi-bot $*" >> {log}\n',
        "python": f'echo "python $*" >> {log}\n',
        "sleep": f'echo "sleep $*" >> {log}\nkill -TERM $PPID\n',
    }
    for name, body in stubs.items():
        path = bin_dir / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    full_env = {"PATH": f"{bin_dir}:/usr/bin:/bin", **env}
    subprocess.run(["sh", str(ROOT / "deploy/docker/start.sh")], env=full_env, timeout=20,
                   capture_output=True, text=True)
    return log.read_text().splitlines()


def test_start_script_runs_the_demo_when_there_is_no_api_key(tmp_path):
    assert run_start(tmp_path, {}) == ["kalshi-bot demo"]


def test_start_script_is_a_dry_run_by_default(tmp_path):
    calls = run_start(tmp_path, {"KALSHI_API_KEY": "k"})
    assert calls == ["python -m kalshi_toolbox.data.corpus", "kalshi-bot daily", "sleep 86400"]


def test_start_script_goes_live_only_on_the_exact_word(tmp_path):
    for mode in ("LIVE", "true", "1", "live "):
        calls = run_start(_fresh(tmp_path, mode), {"KALSHI_API_KEY": "k", "KALSHI_DAILY_MODE": mode})
        assert "kalshi-bot daily" in calls, mode
    calls = run_start(_fresh(tmp_path, "ok"), {"KALSHI_API_KEY": "k", "KALSHI_DAILY_MODE": "live",
                                               "BOT_INTERVAL_SECONDS": "3600"})
    assert calls[1:] == ["kalshi-bot daily --live", "sleep 3600"]


def _fresh(tmp_path, name):
    d = tmp_path / f"run-{abs(hash(name))}"
    d.mkdir()
    return d


# --- the image and the blueprint --------------------------------------------

def test_dockerignore_keeps_keys_state_and_data_out_of_the_build():
    patterns = [l.strip() for l in (ROOT / ".dockerignore").read_text().splitlines()
                if l.strip() and not l.startswith("#")]
    assert patterns[0] == "*"                                     # everything is excluded first
    allowed = {l[1:] for l in patterns if l.startswith("!")}
    assert allowed == {"pyproject.toml", "README.md", "LICENSE", "cli.py", "kalshi_toolbox", "deploy"}
    assert {"**/*.pem", "**/.env*"} <= set(patterns)
    copies = [l for l in (ROOT / "Dockerfile").read_text().splitlines() if l.startswith("COPY")]
    assert copies and not any(l.split()[1] == "." for l in copies)


def test_blueprint_asks_for_the_secrets_and_defaults_to_a_dry_run():
    text = (ROOT / "render.yaml").read_text()
    lines = [l.split("#")[0].rstrip() for l in text.splitlines()]
    for secret in ("KALSHI_API_KEY", "KALSHI_PRIVATE_KEY"):
        i = lines.index(f"      - key: {secret}")
        assert lines[i + 1] == "        sync: false"               # prompted for, never stored here
    i = lines.index("      - key: KALSHI_DAILY_MODE")
    assert lines[i + 1] == "        value: dry"
    assert "  - type: worker" in lines and "    runtime: docker" in lines
    assert "      mountPath: /app/data" in lines
    assert "BEGIN" not in text


def test_dockerfile_has_no_volume_instruction():
    # Railway refuses to build a Dockerfile with VOLUME ("The Dockerfile failed validation").
    instructions = [l.split()[0].upper() for l in (ROOT / "Dockerfile").read_text().splitlines()
                    if l.strip() and not l.startswith(("#", " "))]
    assert "VOLUME" not in instructions


def test_readme_discloses_the_referral_link():
    readme = (ROOT / "README.md").read_text()
    assert "railway.com/deploy/" in readme and "referralCode=" in readme
    assert "carries my referral code" in readme
    # The Kalshi sign-up link is a referral link too, and the same sentence block says so.
    line = next(l for l in readme.splitlines() if "No Kalshi account yet?" in l)
    assert "kalshi.com/r/" in line and "my referral link" in line and "referral bonus" in line


def test_readme_top_has_the_buttons_and_says_which_ones_pay():
    readme = (ROOT / "README.md").read_text()
    top = readme.split("## Install", 1)[0]
    for needle in ("railway.com/deploy/kalshi-ai-trading-bot?referralCode=", "kalshi.com/r/", "Open a Kalshi account"):
        assert needle in top
    # A short note in the same block as the buttons says they are referral links;
    # the detail is in "Run it on a server" and "Connect your Kalshi account".
    assert "The Railway and Kalshi buttons are referral links." in top
    assert "Railway pays me a share" in readme
    assert "render.com" not in readme  # the Render button is gone; render.yaml stays
    # No plain link to the Kalshi home page is left: each one is the disclosed referral link.
    assert "](https://kalshi.com)" not in readme


def test_wizard_discloses_its_referral_link(capsys, tmp_path):
    from kalshi_toolbox import setup_wizard as sw

    assert sw.SIGNUP_PAGE in readme_text()
    with __import__("pytest").raises(sw.SetupError):
        sw.run_setup(root=tmp_path, downloads=tmp_path / "none", ask=lambda prompt: (_ for _ in ()).throw(EOFError))
    out = capsys.readouterr().out
    assert sw.SIGNUP_PAGE in out and "referral link" in out and "bonus" in out


def readme_text():
    return (ROOT / "README.md").read_text()
