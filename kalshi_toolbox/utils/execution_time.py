"""Timestamp shared by exchange evidence and paper reports."""

import re
from datetime import datetime, timezone

# datetime.fromisoformat accepts arbitrary separators and can silently lose
# precision. Do not collapse two executions into the same instant.
_STAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-5][0-9])"
)


def execution_time(raw: object) -> datetime:
    if isinstance(raw, str) and _STAMP.fullmatch(raw):
        try:
            return datetime.fromisoformat(raw).astimezone(timezone.utc)
        except (ValueError, OverflowError):
            pass
    raise ValueError("invalid execution timestamp")
