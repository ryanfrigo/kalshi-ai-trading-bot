"""Fictional copies for the local checker. No account client or runtime files."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from kalshi_toolbox.agent.order_terms import apply_terminal
from kalshi_toolbox.agent.request_index import entry, index_path

EXAMPLES = ("timeout", "accepted", "partial", "lost")
RESTORES = ("rollback", "restored")
OVERLAPS = ("duplicate", "shared", "separate")


def _write(path: Path, *records: dict) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record) + "\n")


@contextmanager
def example(name: str):
    """Use one temporary directory per run and never open a caller-provided file."""
    if name not in EXAMPLES:
        raise ValueError("Unknown example")
    row = dict(
        request_index=1,
        submission_route="cli",
        ts="2025-01-01T12:00:00+00:00",
        ticker="EXAMPLE",
        client_order_id="sample-request",
        order_id=None,
        order_type="limit",
        side="no",
        action="buy",
        count=5,
        price=0.6,
        status="pending",
        order_outcome="outcome_unknown",
    )
    with TemporaryDirectory(prefix="journal-example-") as folder:
        path = Path(folder) / "decision_journal.jsonl"
        _write(index_path(path), entry(row))
        if name == "partial":
            receipt = dict(
                ticker=row["ticker"],
                client_order_id=row["client_order_id"],
                order_id="sample-order",
                status="canceled",
                book_side="ask",
                no_price_dollars="0.6000",
                yes_price_dollars="0.4000",
                initial_count_fp="5.00",
                remaining_count_fp="0.00",
                fill_count_fp="1.25",
                taker_fill_cost_dollars="0.6250",
                maker_fill_cost_dollars="0.00",
            )
            row, _ = apply_terminal(row, receipt, pending=True)
        elif name == "accepted":
            del row["status"], row["order_outcome"]
            row["order_id"] = "sample-order"
        if name != "lost":
            _write(path, row)
        yield path


def _second(first: dict, ticker: str) -> dict:
    ids = dict(order_id="second-order", client_order_id="second-request", ticker=ticker)
    return dict(
        first,
        ts="2025-01-02T12:00:00+00:00",
        terminal_receipt=dict(first["terminal_receipt"], **ids),
        **ids,
    )


@contextmanager
def restore_example(name: str):
    """The short restore has a valid matching index but lacks the last order."""
    if name not in RESTORES:
        raise ValueError("Unknown restore example")
    with example("partial") as path:
        first = json.loads(path.read_bytes())
        second = _second(first, first["ticker"])
        reference = path.with_name("reference.jsonl")
        copy = path.with_name("restore.jsonl")
        original = [first, second]
        restored = original[:1] if name == "rollback" else original
        for target, rows in ((reference, original), (copy, restored)):
            _write(target, *rows)
            _write(index_path(target), *(entry(row) for row in rows))
        yield reference, copy


@contextmanager
def overlap_example(name: str):
    """Two separate fictional copies with a shared ID, a common market or neither."""
    if name not in OVERLAPS:
        raise ValueError("Unknown overlap example")
    with example("partial") as path:
        first = json.loads(path.read_bytes())
        second = first
        if name != "duplicate":
            second = _second(first, first["ticker"] if name == "shared" else "OTHER")
        other = path.with_name("other.jsonl")
        _write(other, second)
        _write(index_path(other), entry(second))
        yield path, other
