"""Display existing local category scores without initializing the scoring system."""

from datetime import datetime
import math
from pathlib import Path
import sqlite3

from kalshi_toolbox.strategies.category_scorer import is_blocked
from kalshi_toolbox.utils.sqlite_snapshot import read_snapshot

_TABLES = {"category_scores", "category_manual_blocks"}


def _category(value: object, seen: set[str]) -> str:
    if not isinstance(value, str) or not value.strip() or not value.isprintable() or value in seen:
        raise ValueError("Invalid category")
    seen.add(value)
    return value


def _scores(db: sqlite3.Connection) -> list[dict]:
    tables = dict(
        db.execute(
            "SELECT lower(name), type FROM sqlite_master "
            "WHERE lower(name) IN ('category_scores', 'category_manual_blocks')"
        )
    )
    if not tables:
        return []
    if tables.keys() != _TABLES or any(kind != "table" for kind in tables.values()):
        raise ValueError("Incomplete score tables")

    blocked, seen = set(), set()
    for row in db.execute("SELECT category FROM category_manual_blocks"):
        _category(row["category"], blocked)

    # Materialize only the public interface of the scorer. Keep extra columns private.
    results = []
    for row in db.execute(
        "SELECT category, score, win_count, total_count, total_pnl, recent_trend, "
        "last_updated, blocked FROM category_scores ORDER BY score DESC"
    ):
        name = _category(row["category"], seen)
        for key in ("score", "total_pnl", "recent_trend"):
            if type(row[key]) not in (int, float) or not math.isfinite(row[key]):
                raise ValueError("Invalid score data")
        if (
            not 0 <= row["score"] <= 100
            or not -1 <= row["recent_trend"] <= 1
            or type(row["win_count"]) is not int
            or type(row["total_count"]) is not int
            or not 0 <= row["win_count"] <= row["total_count"]
            or type(row["blocked"]) is not int
            or row["blocked"] not in (0, 1)
            or not isinstance(row["last_updated"], str)
        ):
            raise ValueError("Invalid score data")
        datetime.fromisoformat(row["last_updated"])
        manual = name in blocked
        results.append(
            dict(
                row,
                manual_block=int(manual),
                blocked=int(bool(row["blocked"] or manual or is_blocked(row["score"]))),
            )
        )
    if blocked - seen:
        raise ValueError("Unmatched manual block")
    return results


def saved_scores() -> list[dict]:
    """An absent database or a history-only copy has no saved scores to show."""
    return read_snapshot(Path("trading_system.db"), _scores) or []
