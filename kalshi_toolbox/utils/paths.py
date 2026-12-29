"""The folder that holds the bot's .env, private key file and trading database."""
from pathlib import Path


def project_root() -> Path:
    """The checkout when the bot runs from one, else the current folder."""
    pkg_parent = Path(__file__).resolve().parents[2]
    return pkg_parent if (pkg_parent / "pyproject.toml").exists() else Path.cwd()
