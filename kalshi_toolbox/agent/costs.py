"""Compare overlapping daily model counters in a private local working directory."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from kalshi_toolbox.clients.usage_record import (
    InvalidUsage,
    amount,
    has_pending,
    parse_usage,
    usage_bytes,
)
from kalshi_toolbox.utils.sqlite_snapshot import read_snapshot

GATEWAY = Path("logs/daily_openrouter_usage.pkl")
WRAPPER = Path("logs/daily_ai_usage.pkl")


@dataclass(frozen=True)
class Meter:
    state: str
    cost: float | None = None
    requests: int | None = None
    paused: bool = False
    limit: float | None = None


def read_meter(path: Path, today: str) -> Meter:
    """Read without locks, creating files, unpickling or repairing a damaged record."""
    try:
        if has_pending(path):
            return Meter("pending")
        before = usage_bytes(path)
        state = "current"
        try:
            record = parse_usage(before) if before is not None else None
        except InvalidUsage:
            # Legacy namespace exports may be missing fields. Show them for
            # diagnosis only, never as evidence that billing is complete.
            record = parse_usage(before, monitoring=True)
            state = "legacy"
        if before != usage_bytes(path) or has_pending(path):
            return Meter("changed")
        if record is None:
            return Meter("missing")
        if record.unavailable or not amount(record.daily_limit) or record.date > today:
            return Meter("unavailable")
        if record.date != today:
            return Meter("stale")
        return Meter(
            state,
            record.total_cost,
            record.request_count,
            record.is_exhausted and (record.request_count > 0 or record.total_cost > 0),
            record.daily_limit,
        )
    except (ValueError, OSError):
        return Meter("unavailable")


def compare(meters: dict[str, Meter]) -> str:
    states = {m.state for m in meters.values()}
    if states - {"current", "missing", "stale"}:
        return "unavailable"
    given = [m for m in meters.values() if m.state == "current"]
    if not given:
        return "empty"
    if any(not amount(m.cost) for m in given):
        return "unavailable"
    values = [Decimal(str(m.cost)) for m in given]
    if max(values) - min(values) > Decimal("1e-9"):
        return "different"
    # The two counters can disagree on coverage despite the same total.
    if len({m.requests for m in given if m.requests is not None}) > 1:
        return "different"
    if len(given) < len(meters):
        return "partial"
    return "consistent"


def usage_days(rows: list, today: str) -> tuple[Meter, dict[str, tuple]]:
    """Require unique local calendar dates and validate rows before aggregation."""
    start = first_day(today)
    daily = {}
    for key, charge, analyses, decisions in rows:
        try:
            valid = type(key) is str and date.fromisoformat(key).isoformat() == key
        except ValueError:
            valid = False
        if (
            not valid
            or key in daily
            or key > today
            or not amount(charge)
            or any(type(n) is not int or n < 0 for n in (analyses, decisions))
        ):
            return Meter("unavailable"), {}
        if key >= start:
            daily[key] = (charge, analyses, decisions)
    if today not in daily:
        return Meter("missing"), daily
    return Meter("current", daily[today][0]), daily


# A future date is a clock error. Include it for validation.
DAILY_QUERY = """
    SELECT date, total_ai_cost, analysis_count, decision_count
    FROM daily_cost_tracking
    WHERE date >= ? OR date IS NULL OR date NOT GLOB '????-??-??'
    LIMIT 9
"""


def first_day(today: str) -> str:
    return (date.fromisoformat(today) - timedelta(days=6)).isoformat()


def _db_meter(root: Path, today: str) -> Meter:
    def read(db):
        schema = db.execute(
            "SELECT type FROM sqlite_master WHERE name='daily_cost_tracking'"
        ).fetchone()
        if not schema or schema["type"] != "table":
            return Meter("unavailable")
        values = db.execute(DAILY_QUERY, (first_day(today),)).fetchall()
        return usage_days(values, today)[0]

    try:
        return read_snapshot(root / "trading_system.db", read) or Meter("missing")
    except (ValueError, OSError, sqlite3.Error):
        return Meter("unavailable")


def local_meters(root: Path) -> dict[str, Meter]:
    """For a stopped writer's copy. Reject visible movement during the comparison."""
    today = date.today().isoformat()
    try:
        if not root.is_dir() or root.is_symlink():
            raise ValueError
        before = {
            "gateway": read_meter(root / GATEWAY, today),
            "wrapper": read_meter(root / WRAPPER, today),
        }
        db = _db_meter(root, today)
        for name, path in (("gateway", GATEWAY), ("wrapper", WRAPPER)):
            if before[name] != read_meter(root / path, today):
                before[name] = Meter("changed")
        if today != date.today().isoformat():
            raise ValueError
        return {"database": db, **before}
    except (ValueError, OSError):
        return {name: Meter("unavailable") for name in ("database", "gateway", "wrapper")}


def cost_review(root: Path | None, *, values: bool = False) -> dict:
    if root is None:
        meters = {
            "database": Meter("current", 2.10),
            "gateway": Meter("current", 2.142, 306),
            "wrapper": Meter("current", 2.10, 300),
        }
    else:
        meters = local_meters(root)

    status = compare(meters)
    if status == "different" and any(m.state != "current" for m in meters.values()):
        status = "partial"
    report = {
        "source": "fictional" if root is None else "local",
        "status": status,
        "records": {name: m.state for name, m in meters.items()},
        "invoice_verified": False,
    }
    if (root is None or values) and status in ("consistent", "different"):
        report["amounts"] = {name: m.cost for name, m in meters.items()}
        report["requests"] = {
            name: m.requests for name, m in meters.items() if m.requests is not None
        }
    return report


NEXT_STEPS = {
    "consistent": "Local counters agree. Check the billing period and invoice separately.",
    "different": "Counters differ. Match attempts and charges by ID against the provider invoice.",
    "unavailable": "Preserve all evidence. Check pending markers, missing tables and active writers.",
    "partial": "Only some counters are current. Check the launch folder and billing dates.",
    "empty": "No current local records. Verify the working directory and local calendar day.",
}


def display(report: dict) -> str:
    demo = report["source"] == "fictional"
    lines = ["Fictional model costs" if demo else "Local model costs today"]
    for name, status in report["records"].items():
        label = f"{name.title():<10}  {status}"
        if "amounts" in report:
            cost = Decimal(str(report["amounts"][name]))
            places = max(2, -cost.normalize().as_tuple().exponent)
            label += f"  ${cost:.{places}f}"
            if name in report["requests"]:
                label += f"  {report['requests'][name]} requests"
        lines.append(label)
    lines.append(NEXT_STEPS[report["status"]])
    if demo:
        lines.append("The gateway shows six more attempts. At $0.007 each, the gap is $0.042.")
        lines.append("A timeout can incur a charge. Request IDs are needed to explain this gap.")
    lines.append("Sources overlap. Never add these counters. Provider billing is unverified.")
    return "\n".join(lines)
