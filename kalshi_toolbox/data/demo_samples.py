"""Read only the two known fictional inputs shipped with the installed package."""

import hashlib
import json
from pathlib import Path

from kalshi_toolbox.utils.records import stable_copy

_FILES = (
    ("demo_journal.jsonl", "8dca443768d048656faf648972ebdbc38540f59491087eab3ef69edd60a9cde5"),
    ("demo_settlements.jsonl", "99faefb0bb942785d14c1edbe5d2997b4c380247466d6f725f9a4ec17454da2f"),
)


def _example(directory: Path, name: str, expected: str) -> list[dict]:
    with stable_copy(directory / name, 64 * 1024) as data:
        # Check the same bytes we parse. A broken install must never silently
        # substitute unrelated records or give an apparently empty report.
        canonical = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(canonical).hexdigest() != expected:
            raise ValueError("Incomplete demo data")
        return [json.loads(line) for line in canonical.splitlines()]


def policy_samples(directory: Path) -> tuple[list[dict], list[dict]]:
    journal, settlements = (_example(directory, name, digest) for name, digest in _FILES)
    return journal, settlements
