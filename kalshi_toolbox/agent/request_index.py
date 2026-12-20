"""Independent, local evidence that a guarded request was recorded.

Keep the journal and its .requests.jsonl sibling together during backup/restore.
A missing or stale copy of either one must stop new submissions. This detects
accidents, not intentional rewrites, the loss of both files, or older requests
written before the index existed. No exchange data or account access required.
"""

import hashlib
import json
import math
import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from kalshi_toolbox.agent.order_links import OrderReferences
from kalshi_toolbox.agent.order_terms import apply_terminal, verify_saved_terms
from kalshi_toolbox.utils.records import RecordError, read_records, record_version, same_records

_FIELDS = (
    "ts",
    "client_order_id",
    "submission_route",
    "ticker",
    "action",
    "side",
    "order_type",
    "expiration_ts",
    "reduce_only_ioc",
)


def index_path(path: Path) -> Path:
    return path.with_name(path.name + ".requests.jsonl")


def watch_pair(path: Path) -> Callable[[], bool]:
    """Detect a replacement between the two reads or while waiting for a write.

    The journal lock serializes cooperating writers. A version comparison also
    catches a visible edit to either file by an external process.
    """
    sibling = index_path(path)

    def versions() -> tuple:
        return record_version(path), record_version(sibling)

    initial = versions()
    return lambda: versions() == initial


def private_file(path: Path) -> bool:
    """A journal and its index must both be private to their POSIX owner."""
    if os.name != "posix":
        return True
    try:
        info = path.lstat()
    except FileNotFoundError:
        return True
    return info.st_uid == os.geteuid() and not info.st_mode & 0o077


def entry(row: dict) -> dict:
    """Bind the original terms even after a partial fill or improved price."""
    terms = {key: row[key] for key in _FIELDS if key in row}
    terms["count"] = row.get("original_count", row.get("count"))
    terms["price"] = row.get("requested_price", row.get("price"))
    encoded = json.dumps(terms, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return {"v": 1, "intent": hashlib.sha256(encoded.encode()).hexdigest()}


def _result(row: dict) -> None:
    """Check the local prerequisites. Settlement records must verify actual dollars."""
    result = row.get("outcome")
    if result is None:
        return
    try:
        if (
            row.get("action") != "buy"
            or not isinstance(result, dict)
            or type(result.get("won")) is not bool
            or type(result.get("pnl")) not in (int, float)
            or not math.isfinite(result["pnl"])
            or result.get("pnl_source") not in ("position_match", "allocated_settlement")
            or verify_saved_terms(row) is None
        ):
            raise ValueError
        settled = result.get("settled_time")
        if settled is not None and datetime.fromisoformat(settled).tzinfo is None:
            raise ValueError
    except (KeyError, TypeError, ValueError, ArithmeticError, OSError):
        raise RecordError("A saved outcome requires a verified purchase and valid result") from None


def verify(path: Path, rows: list[dict]) -> None:
    """Compare only indexed rows, preserving support for older journals."""
    expected = []
    for row in rows:
        if "request_index" in row:
            version = row["request_index"]
            if type(version) is not int or version != 1:
                raise RecordError("Unsupported request index")
            _result(row)
            expected.append(entry(row))
    index = index_path(path)
    if record_version(index, require_content=True) is None:
        if not expected:
            return
    elif expected:
        if not private_file(path) or not private_file(index):
            raise RecordError("Indexed records must be private")
        try:
            OrderReferences.collect(rows)
        except ValueError:
            raise RecordError("Conflicting request or order identifiers") from None
        if same_records(read_records(index), expected):
            return
    raise RecordError("Request index disagrees with the journal")


def _evidence(row: dict) -> dict:
    # Preserve the original decision, including its time and forecast.
    return {k: v for k, v in row.items() if k not in ("rationale", "outcome")}


def verify_reconciliation(before: list[dict], after: list[dict]) -> None:
    """Only the original dispatch path can acknowledge or reject a request.

    After independent index checks on both snapshots, an unresolved or open
    request may gain a matching receipt. Final evidence cannot be replaced.
    """
    old = (row for row in before if "request_index" in row)
    new = (row for row in after if "request_index" in row)
    for prior, proposed in zip(old, new, strict=True):
        result = prior.get("outcome")
        if result is not None:
            # An older result may lack resolution time. Never replace an
            # existing timestamp or change any of the settlement amounts.
            saved = proposed.get("outcome")
            if result.get("settled_time") is None and saved and saved.get("settled_time"):
                result = dict(result, settled_time=saved["settled_time"])
            if not same_records([result], [saved]):
                raise RecordError("Cannot replace an existing result")
        if same_records([_evidence(prior)], [_evidence(proposed)]):
            continue
        if "terminal_receipt" in prior or prior.get("voided") is True:
            raise RecordError("Cannot replace final request evidence")
        try:
            checked, _ = apply_terminal(
                prior, proposed["terminal_receipt"], pending=prior.get("status") == "pending"
            )
        except (KeyError, TypeError, ValueError, ArithmeticError, OSError):
            raise RecordError("A matching final receipt is required") from None
        if not same_records([_evidence(checked)], [_evidence(proposed)]):
            raise RecordError("Changes must agree with the final receipt")
