"""Inspect an inactive copy of a guarded decision journal and its request index.

COPY must name the journal. Keep its .requests.jsonl file alongside it.
A copy check makes no writes. Examples use temporary fictional records.
Neither mode requires credentials, connects to the exchange or repairs files.
Even matching copies cannot rule out an old backup or prove exchange activity.
"""

import json
import sys
from pathlib import Path

from kalshi_toolbox.agent.journal import is_rejection
from kalshi_toolbox.agent.journal_examples import EXAMPLES, example
from kalshi_toolbox.agent.request_index import index_path
from kalshi_toolbox.agent.submissions import (
    SubmissionHold,
    read_submission_rows,
    unresolved,
    validate_claims,
)
from kalshi_toolbox.utils.records import record_version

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
}
_USAGE = (
    "python -B -m kalshi_toolbox.agent.journal_check (COPY | --example {"
    + ",".join(EXAMPLES)
    + "})"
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


def check_copy(path: Path) -> str:
    """Only fixed codes leave the review, including on malformed or linked files."""
    try:
        index = index_path(path)
        before = record_version(path), record_version(index)
        if before == (None, None):
            return "missing"
        result = _inspect(read_submission_rows(path))
        if before != (record_version(path), record_version(index)):
            return "changed"
        return result
    except SubmissionHold as exc:
        return "not_private" if str(exc) == "journal_not_private" else "conflict"
    except OSError:
        return "unreadable"
    except (ValueError, KeyError, TypeError, ArithmeticError, RecursionError):
        return "conflict"


def main(args: list[str]) -> int:
    if args in (["--help"], ["-h"]):
        print(_USAGE)
        print(__doc__)
        return 0
    if len(args) == 2 and args[0] == "--example" and args[1] in EXAMPLES:
        details = dict(scope="fictional_example", example=args[1])
        try:
            with example(args[1]) as path:
                code = check_copy(path)
        except OSError:
            code = "unreadable"
    elif len(args) == 1 and args[0] and not args[0].startswith("-"):
        details = dict(scope="local_copy_only")
        code = check_copy(Path(args[0]))
    else:
        print(_USAGE, file=sys.stderr)
        return 2
    review = code != "matched"
    print(json.dumps(dict(details, code=code, message=MESSAGES[code], review_required=review)))
    return 1 if review else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
