"""Local JSONL snapshots with short writer locks and stale-read detection."""

from __future__ import annotations

import json
from pathlib import Path

from kalshi_toolbox.utils.usage_files import (
    RecordError, open_record, record_version, replace_bytes_locked, writer_lock,
)


class PendingOrder(RecordError):
    """Another intent must be reconciled before submitting an order."""


class PolicyChanged(RecordError):
    """The policy read for this entry no longer matches the active file."""


class Snapshot(list):
    """Pass the original file revision through the pure reconciliation steps."""

    def __init__(self, rows: list, source: Path, revision: tuple | None, complete: bool):
        super().__init__(rows)
        self.source = source
        self.revision = revision
        self.complete = complete


def updated_rows(source: list, rows: list) -> list:
    if isinstance(source, Snapshot):
        return Snapshot(rows, source.source, source.revision, source.complete)
    return rows


def unique_fields(pairs: list) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field")
    return obj


def _line(record: dict) -> str:
    if not isinstance(record, dict):
        raise RecordError("Expected a journal object.")
    return json.dumps(record, allow_nan=False) + "\n"


def read(path: Path) -> Snapshot:
    before = record_version(path)
    rows = []
    complete = True
    if before is not None:
        with open_record(path) as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line.decode("utf-8"), object_pairs_hook=unique_fields)
                    _line(record)  # Also rejects non-finite numbers, including 1e400.
                except (ValueError, RecursionError):
                    # Preserve the legacy diagnostic view of readable lines.
                    # A partial view is never a valid basis for a write.
                    complete = False
                else:
                    rows.append(record)
    if record_version(path) != before:
        raise RecordError("Journal changed during the read. Reload before reconciling.")
    return Snapshot(rows, path.absolute(), before, complete)


def save_locked(path: Path, records: list) -> None:
    """Replace a checked snapshot while the caller holds writer_lock(path)."""
    data = "".join(_line(row) for row in records).encode("utf-8")
    if isinstance(records, Snapshot):
        if not records.complete or records.source != path.absolute():
            raise RecordError("Incomplete or unrelated journal. Preserve the original file.")
        expected = records.revision
    else:
        # Plain lists are allowed to initialize a new journal only.
        expected = None
    if record_version(path) != expected:
        raise RecordError("Journal changed. Reload and repeat reconciliation before saving.")
    replace_bytes_locked(path, data)


def save(records: list, path: Path) -> None:
    with writer_lock(path):
        save_locked(path, records)


def append(record: dict, path: Path) -> None:
    with writer_lock(path):
        rows = read(path)
        rows.append(record)
        save_locked(path, rows)


def reserve_order(
    record: dict, path: Path, expected: tuple | None, *, gate: tuple[Path, tuple | None] | None = None,
) -> Snapshot:
    """Install a pending record before transport, without locking across network I/O."""
    with writer_lock(path):
        rows = read(path)
        if not rows.complete:
            raise RecordError("Incomplete journal. Reconcile before trading.")
        for row in rows:
            outstanding = row.get("status") == "pending" and row.get("voided") is not True
            if outstanding or row.get("client_order_id") == record["client_order_id"]:
                raise PendingOrder("Check pending orders and request IDs before submitting.")
        if rows.revision != expected:
            raise RecordError("Journal changed while checking account state.")
        # The policy updater also holds this journal lock when replacing the gate.
        if gate is not None and record_version(gate[0]) != gate[1]:
            raise PolicyChanged("Policy changed during preflight.")
        rows.append(record)
        save_locked(path, rows)
        rows.revision = record_version(path)
        if rows.revision is None:
            raise RecordError("Missing order reservation.")
        return rows


def finish_order(reservation: Snapshot, receipt: dict) -> None:
    """Replace only the reserved row, and only on the exact snapshot we wrote."""
    if (not isinstance(reservation, Snapshot) or not reservation
            or reservation[-1].get("status") != "pending"
            or reservation[-1]["client_order_id"] != receipt["client_order_id"]):
        raise RecordError("Receipt has no matching reservation.")
    save(updated_rows(reservation, [*reservation[:-1], receipt]), reservation.source)
