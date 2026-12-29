"""Detect lost or changed policy inputs across local runs.

Fingerprints are private continuity checks, not proof of origin or ownership.
A person or process able to replace the files can also replace the checks.
"""

from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re

from kalshi_toolbox.agent.journal_store import Snapshot, save_locked
from kalshi_toolbox.utils.usage_files import RecordError, record_version, replace_bytes_locked, writer_lock


# Notes and resolution-time enrichment can change without affecting any rule.
_FIELDS = (
    "ticker", "source", "strategy", "ts", "order_id", "client_order_id",
    "action", "count", "side", "price", "category", "method", "est_prob", "edge",
    "voided", "status",
)


def _fingerprint(row: dict) -> str:
    data = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def history(records: list[dict], settlements: list[dict]) -> dict:
    """Track the settled inputs actually used, plus their independent settlement rows."""
    inputs = []
    for row in records:
        outcome = row.get("outcome")
        if outcome:
            evidence = {k: row.get(k) for k in _FIELDS}
            # Earlier releases recorded void and scalar results as won=False. Keep
            # their fingerprints, or every saved gate with one would be held.
            evidence.update(won=bool(outcome.get("won")), pnl=outcome.get("pnl"))
            inputs.append(_fingerprint(evidence))
    return {
        "version": 1,
        "settled": sorted(inputs),
        "settlements": sorted(_fingerprint(r) for r in settlements),
    }


def valid_history(policy: dict) -> bool:
    if "_history" not in policy:
        return True  # Earlier releases recorded only the sample count.
    previous = policy["_history"]
    if not isinstance(previous, dict) or set(previous) != {"version", "settled", "settlements"}:
        return False
    if type(previous["version"]) is not int or previous["version"] != 1:
        return False
    for key in ("settled", "settlements"):
        rows = previous[key]
        if not isinstance(rows, list) or not all(
            isinstance(item, str) and re.fullmatch("[a-f0-9]{64}", item) for item in rows
        ):
            return False
    meta = policy.get("meta")
    count = meta.get("settled_n") if isinstance(meta, dict) else None
    return type(count) is int and count == len(previous["settled"])


def hold_reason(previous: dict, current: dict) -> str | None:
    """Use the count floor for legacy files and compare multisets for newer ones."""
    meta = previous.get("meta")
    count = meta.get("settled_n") if isinstance(meta, dict) else None
    if type(count) is int and current["meta"]["settled_n"] < count:
        return "fewer_settled"
    if "_history" in previous:
        for key in ("settled", "settlements"):
            if Counter(previous["_history"][key]) - Counter(current["_history"][key]):
                return "history_changed"
    return None


def rules(policy: dict) -> dict:
    """Keep per-record fingerprints out of machine-readable reports and rule diffs."""
    return {k: v for k, v in policy.items() if k != "_history"}


def save_improvement(
    path: Path, expected: tuple | None, policy: dict, journal: Snapshot, settlements: Snapshot,
    *, new_outcomes: bool, new_settlements: bool,
) -> None:
    """Check all three snapshots together. Commit the derived policy last.

    Each replacement is atomic. An interruption between replacements can
    leave new evidence with the old gate. Re-run after checking the inputs.
    """
    data = json.dumps(policy, allow_nan=False, indent=2).encode("utf-8")
    inputs = (settlements, journal)
    if any(not isinstance(s, Snapshot) or not s.complete or s.source.parent != path.parent
           for s in inputs):
        raise RecordError("Incomplete or unrelated policy inputs.")
    versions = {s.source: s.revision for s in inputs}
    versions[path] = expected
    if len(versions) != 3:
        raise RecordError("Expected three distinct policy files.")
    with ExitStack() as locks:
        for file in sorted(versions):
            locks.enter_context(writer_lock(file))
        if any(record_version(file) != version for file, version in versions.items()):
            raise RecordError("Policy evidence changed. Reload before repeating reconciliation.")
        if new_settlements:
            save_locked(settlements.source, settlements)
        if new_outcomes:
            save_locked(journal.source, journal)
        if record_version(path) != expected:
            raise RecordError("Saved policy changed.")
        replace_bytes_locked(path, data)
