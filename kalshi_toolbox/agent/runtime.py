"""Keep the default agent records with the governor, independent of launch folder."""

from pathlib import Path

from kalshi_toolbox.risk import risk_governor
from kalshi_toolbox.utils.usage_files import replace_bytes_locked, writer_lock


class RuntimeConflict(ValueError):
    """A second directory contains records that might still be binding."""


_RECORDS = ("decision_journal.jsonl", "edge_policy.json", "settlements.jsonl", "learnings.jsonl")


def runtime_dir() -> Path:
    """Check known legacy locations. Never infer which copy should win."""
    active = risk_governor.resolve_state_path().parent
    default = Path(risk_governor.DEFAULT_STATE_PATH).parent
    legacy = Path.cwd() / "data" / "runtime"
    for other in {legacy, default}:
        if other == active or other.resolve() == active.resolve():
            continue
        for name in _RECORDS:
            try:
                (other / name).lstat()
            except FileNotFoundError:
                continue
            raise RuntimeConflict(
                "Found agent records outside the active runtime directory. Stop writers and "
                "reconcile the launch folder, installation and KALSHI_RUNTIME_DIR before continuing."
            )
    return active


def record_path(default: str, path: str | Path | None = None) -> Path:
    """Resolve legacy default names at use time. Preserve explicit library paths."""
    if path is None or Path(path) == Path(default):
        return runtime_dir() / Path(default).name
    return Path(path)


def save_report(markdown: str) -> Path:
    path = runtime_dir() / "report.md"
    with writer_lock(path):
        replace_bytes_locked(path, markdown.encode("utf-8"))
    return path
