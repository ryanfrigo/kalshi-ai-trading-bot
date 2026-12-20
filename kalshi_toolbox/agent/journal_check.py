"""Inspect an inactive copy of a guarded decision journal and its request index.

COPY must name the journal. Keep its .requests.jsonl file alongside it.
For --restore, first supply an independently retained REFERENCE journal,
then the restored COPY intended to match that snapshot. Keep both indexes.
The check compares all saved fields, including notes, in record order.
An extra or missing row requires review. It cannot tell which copy is newer.

Use --overlap for journals intended to be separate. It checks exact order IDs
against order IDs, exact request IDs against request IDs, then market labels
ignoring case. Even a rejected or canceled request is part of the history.
A common market is a reason to review, never a claim of ownership or a fill.

Try --example rollback or --example shared with disposable fictional records.
Checks on supplied copies make no writes. No credentials or exchange access.
Even matching copies cannot rule out an old backup or prove exchange activity.
"""

import json
import sys
from pathlib import Path

from kalshi_toolbox.agent.journal import is_rejection
from kalshi_toolbox.agent.journal_examples import (
    EXAMPLES,
    OVERLAPS,
    RESTORES,
    example,
    overlap_example,
    restore_example,
)
from kalshi_toolbox.agent.order_links import OrderReferences
from kalshi_toolbox.agent.request_index import index_path
from kalshi_toolbox.agent.submissions import (
    SubmissionHold,
    read_submission_rows,
    unresolved,
    validate_claims,
)
from kalshi_toolbox.utils.position_book import checked_ticker
from kalshi_toolbox.utils.records import record_version, same_records

MESSAGES = {
    "matched": "Local request records agree. Verify actual activity and ownership separately.",
    "missing": "Neither file was found. Check the location of the inactive copy.",
    "empty": "The journal has no records to check. Confirm the copy is complete.",
    "changed": "The copy changed during review. Pause writers and check a stable copy.",
    "unreadable": "The files could not be read. Check access to both copies.",
    "not_private": "Use private copies owned by the current user with owner-only permissions.",
    "conflict": "Records are incomplete or inconsistent. Preserve both files and reconcile privately.",
    "unindexed": "Some records have no request index. Check older history separately.",
    "pending": "A request has an unknown outcome. Do not retry. Check the exchange privately.",
    "no_receipt": "An acknowledgement lacks a final receipt. Check open orders and fills privately.",
    "shared_ids": "An order or request ID is in both journals. Reconcile privately before combining records.",
    "shared_market": "Both journals name the same market. Check fills and ownership separately.",
    "no_overlap": "No common IDs or markets found in these copies. Other activity and ownership are unverified.",
    "overlap_missing": "A journal pair is absent. Verify both locations.",
    "same_files": "Use two distinct copies. A journal cannot verify itself.",
    "restore_missing": "A complete pair is absent. Check the reference and restore locations.",
    "restore_short": "The restored records stop early. Preserve both copies and check missing requests.",
    "restore_extra": "The restore includes extra records. Verify the reference and review both copies.",
    "restore_differs": "The records differ. Preserve both copies and review the discrepancy privately.",
    "restore_matched": "The local records match. Verify the snapshot date and exchange activity independently.",
}
_USAGE = (
    "python -B -m kalshi_toolbox.agent.journal_check (COPY | --restore REFERENCE COPY "
    "| --overlap LEFT RIGHT | --example {" + ",".join(EXAMPLES + RESTORES + OVERLAPS) + "})"
)


def _inspect(rows: list[dict]) -> str:
    if not rows:
        return "empty"
    validate_claims(rows, allow_open=True)
    if any(map(unresolved, rows)):
        return "pending"
    if any("request_index" not in row for row in rows):
        return "unindexed"
    for row in rows:
        if not all(row.get(k) for k in ("client_order_id", "order_type", "submission_route")):
            return "conflict"
        if not is_rejection(row) and "terminal_receipt" not in row:
            return "no_receipt"
    return "matched"


def _restore(reference: list[dict], copy: list[dict]) -> str:
    """Compare all fields in record order, ignoring only JSON layout and key order."""
    common = min(len(reference), len(copy))
    if not same_records(reference[:common], copy[:common]):
        return "restore_differs"
    if len(copy) < len(reference):
        return "restore_short"
    if len(copy) > len(reference):
        return "restore_extra"
    return "restore_matched"


def _overlap(left: list[dict], right: list[dict]) -> str:
    """Keep order and request namespaces separate. Never infer ownership."""
    if OrderReferences.collect(left).overlaps(OrderReferences.collect(right)):
        return "shared_ids"
    markets = {checked_ticker(row["ticker"]).upper() for row in left}
    other = {checked_ticker(row["ticker"]).upper() for row in right}
    return "shared_market" if not markets.isdisjoint(other) else "no_overlap"


def _check(paths: tuple[Path, ...], *, overlap: bool = False) -> str:
    """Observe both pairs for the whole comparison. Only fixed codes leave this function."""
    try:
        files = [member for path in paths for member in (path, index_path(path))]
        before = tuple(record_version(member) for member in files)
        if any(before[i : i + 2] == (None, None) for i in range(0, len(before), 2)):
            if len(paths) == 1:
                return "missing"
            return "overlap_missing" if overlap else "restore_missing"
        # Different names, including paths through a directory alias, can
        # identify the very same local files. They cannot corroborate a restore.
        present = [version for version in before if version is not None]
        if len(paths) == 2 and len(set(present)) != len(present):
            return "same_files"
        copies = [read_submission_rows(path) for path in paths]
        for rows in copies:
            result = _inspect(rows)
            if result != "matched":
                break
        else:
            compare = _overlap if overlap else _restore
            result = "matched" if len(copies) == 1 else compare(*copies)
        if before != tuple(record_version(member) for member in files):
            return "changed"
        return result
    except SubmissionHold as exc:
        return {
            "journal_not_private": "not_private",
            "journal_changed": "changed",
        }.get(str(exc), "conflict")
    except OSError:
        return "unreadable"
    except (ValueError, KeyError, TypeError, ArithmeticError, RecursionError):
        return "conflict"


def check_copy(path: Path) -> str:
    return _check((path,))


def check_restore(reference: Path, copy: Path) -> str:
    """Check an inactive restore against a separately retained same-time snapshot."""
    return _check((reference, copy))


def check_overlap(left: Path, right: Path) -> str:
    """Find shared claims or markets in two separately managed inactive copies."""
    return _check((left, right), overlap=True)


def main(args: list[str]) -> int:
    if args in (["--help"], ["-h"]):
        print(_USAGE)
        print(__doc__)
        return 0
    if len(args) == 2 and args[0] == "--example" and args[1] in EXAMPLES + RESTORES + OVERLAPS:
        details = dict(scope="fictional_example", example=args[1])
        try:
            if args[1] in RESTORES:
                with restore_example(args[1]) as pair:
                    code = check_restore(*pair)
            elif args[1] in OVERLAPS:
                with overlap_example(args[1]) as pair:
                    code = check_overlap(*pair)
            else:
                with example(args[1]) as path:
                    code = check_copy(path)
        except OSError:
            code = "unreadable"
    elif (
        len(args) == 3
        and args[0] in ("--restore", "--overlap")
        and all(value and not value.startswith("-") for value in args[1:])
    ):
        if args[0] == "--restore":
            details = dict(scope="local_restore_only")
            code = check_restore(Path(args[1]), Path(args[2]))
        else:
            details = dict(scope="two_local_journals")
            code = check_overlap(Path(args[1]), Path(args[2]))
    elif len(args) == 1 and args[0] and not args[0].startswith("-"):
        details = dict(scope="local_copy_only")
        code = check_copy(Path(args[0]))
    else:
        print(_USAGE, file=sys.stderr)
        return 2
    review = code not in ("matched", "restore_matched", "no_overlap")
    print(json.dumps(dict(details, code=code, message=MESSAGES[code], review_required=review)))
    return 1 if review else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
