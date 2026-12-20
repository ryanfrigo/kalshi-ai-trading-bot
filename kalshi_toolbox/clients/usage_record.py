"""Read the small daily usage format without executing a pickle.

Keep the existing wire format so an upgrade cannot silently create a second
spending allowance. Accept only the exact bytes produced by serializing a
known, locally constructed record of primitive fields. No payload can select
a constructor or be passed to pickle.load.
"""

from __future__ import annotations

import math
import pickle
import pickletools
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

from kalshi_toolbox.clients.llm_types import DailyUsageTracker
from kalshi_toolbox.utils.usage_files import open_record

MAX_BYTES = 2048
_FIELDS = frozenset(DailyUsageTracker.__dataclass_fields__)
_SCALARS = {"SHORT_BINUNICODE", "BININT", "BININT1", "BININT2", "LONG1", "BINFLOAT", "NONE"}


class InvalidUsage(ValueError):
    """An incompatible record must never be treated as an unused allowance."""


def amount(value: object) -> bool:
    return type(value) in (float, int) and 0 <= value <= 1e15 and math.isfinite(value)


def _timestamp(raw: bytes) -> datetime:
    if len(raw) != 10:
        raise ValueError
    return datetime(
        int.from_bytes(raw[:2], "big"),
        raw[2] & 127,
        *raw[3:7],
        int.from_bytes(raw[7:], "big"),
        fold=raw[2] >> 7,
    )


def _decode(data: bytes, *, monitoring: bool) -> DailyUsageTracker:
    # Inspect primitive arguments only. Re-encoding below checks the framing,
    # class, keys, value types, memo entries and every byte after the last value.
    if data[:2] not in (b"\x80\x04", b"\x80\x05") or len(data) > MAX_BYTES:
        raise ValueError
    ops = [(op.name, arg) for op, arg, _ in pickletools.genops(data) if op.name != "MEMOIZE"]
    values = {}
    for i, (kind, field) in enumerate(ops):
        if kind != "SHORT_BINUNICODE" or field not in _FIELDS:
            continue
        if field in values:
            raise ValueError
        token, arg = ops[i + 1]
        if field == "last_exhausted_time" and token != "NONE":
            arg = _timestamp(ops[i + 4][1])
        elif token in ("NEWTRUE", "NEWFALSE"):
            arg = token == "NEWTRUE"
        elif token not in _SCALARS:
            raise ValueError
        values[field] = arg

    if type(values.get("date")) is not str:
        raise ValueError
    today = date.fromisoformat(values["date"])
    if today.isoformat() != values["date"] or today > date.today():
        raise ValueError
    tracker = DailyUsageTracker(**values)
    if (
        not amount(tracker.total_cost)
        or type(tracker.request_count) is not int
        or not 0 <= tracker.request_count <= 2**63 - 1
        or type(tracker.is_exhausted) is not bool
        or type(tracker.daily_limit) not in (float, int)
        or type(tracker.unavailable) is not bool
        or (tracker.unavailable and not tracker.is_exhausted)
    ):
        raise ValueError
    # Older records predate the explicit corruption marker.
    if "unavailable" not in values:
        del tracker.unavailable
    if set(values) >= _FIELDS - {"unavailable"} and pickle.dumps(tracker, data[1]) == data:
        return tracker
    # Some diagnostic exports used a namespace. Never grant spend from one.
    if monitoring and pickle.dumps(SimpleNamespace(**values), data[1]) == data:
        if "daily_limit" not in values:
            tracker.daily_limit = 50.0
        return tracker
    raise ValueError


def usage_bytes(path: Path) -> bytes | None:
    if path.parent.is_symlink():
        raise InvalidUsage
    try:
        with open_record(path) as stream:
            data = stream.read(MAX_BYTES + 1)
    except FileNotFoundError:
        return None
    if len(data) > MAX_BYTES:
        raise InvalidUsage
    return data


def pending_path(path: Path) -> Path:
    return path.with_name(path.name + ".pending")


def has_pending(path: Path) -> bool:
    # Even a truncated marker represents work that might have been billed.
    return usage_bytes(pending_path(path)) is not None


def parse_usage(data: bytes, *, monitoring: bool = False) -> DailyUsageTracker:
    try:
        return _decode(data, monitoring=monitoring)
    except Exception:
        raise InvalidUsage(
            "Verify the daily usage file against independent billing records."
        ) from None
