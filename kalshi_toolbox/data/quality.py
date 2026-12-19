"""Offline capture preflight. Read no credentials, strategies or outcome files."""
from __future__ import annotations

import json
import zlib
from datetime import date
from pathlib import Path

from kalshi_toolbox.data import corpus
from kalshi_toolbox.data.snapshot import Day, SnapshotError, check_rows, date_bound


MESSAGES = {
    "demo_only": "Use --demo alone or with --json. It accepts no input files or date range.",
    "window": "Choose valid inclusive YYYYMMDD dates in chronological order.",
    "no_files": "No daily snapshots found for this window.",
    "unreadable": "Check for broken gzip, invalid JSON, duplicate keys, links and file permissions.",
    "filename": "Check the UTC date in markets_YYYYMMDD.jsonl.gz.",
    "timestamp": "Check capture and close times, timezone offsets and UTC dates.",
    "empty": "The capture contains no markets.",
    "unquoted": "No market still open had an ask strictly between zero and one.",
    "price_schema": "Expected dollar prices for both sides and the last trade. Check the units and field names.",
    "volume_schema": "Check volume and open interest fields and their precision.",
    "size_schema": "Check fixed-point strings for displayed contract sizes.",
    "conflicting_quotes": "Inspect crossed quotes and conflicting opposite sides.",
    "duplicate_market": "A market has contradictory rows in one capture.",
    "duplicate_row": "Identical rows were counted once.",
    "identity": "Check market and parent event IDs for missing values or a changed link.",
    "outcomes_in_input": "Keep settlement results and profit fields outside a decision snapshot.",
    "missing_days": "Some UTC days lack a usable capture. Never fill them with later prices.",
    "legacy_time": "Older captures lack a page start time. The last page may have arrived after the timestamp.",
    "missing_depth": "Displayed sizes are incomplete. Depth-limited replay can skip orders.",
    "missing_events": "Some markets lack a parent event. This can prevent grouped comparisons.",
    "market_drop": "Market count fell by more than half on adjacent days. Check coverage before interpreting changes.",
    "past_close": "Some markets had already closed when captured. They cannot supply new entries.",
}


def read_checked_day(path: Path, parents: dict[str, str]) -> Day:
    """The preflight and the backtest accept the same inputs."""
    try:
        day = date_bound(path.name[8:16])
        if not day or path.name != f"markets_{day:%Y%m%d}.jsonl.gz":
            raise ValueError
    except ValueError:
        raise SnapshotError("filename") from None
    try:
        _, rows = corpus.read_day(path)
        return check_rows(day, rows, parents)
    except (
        OSError,
        EOFError,
        ValueError,
        AttributeError,
        TypeError,
        zlib.error,
        OverflowError,
        RecursionError,
    ):
        raise SnapshotError("unreadable") from None


def _summary(source, issues, warnings=(), **counts) -> dict:
    return {
        "source": source,
        "status": "review" if issues else "ok",
        "issues": sorted(set(issues)),
        "warnings": sorted(set(warnings) - set(issues)),
        **counts,
    }


def _demo() -> dict:
    stamp = "2030-01-01T12:00:00Z"
    row = {
        "ticker": "FERRY",
        "event_ticker": "HARBOR",
        "ts": stamp,
        "capture_started_at": stamp,
        "close": "2030-01-03T00:00:00Z",
        "yes_ask": 0.42,
        "yes_bid": 0.4,
        "no_bid": 0.58,
        "no_ask": 0.6,
        "yes_ask_size_fp": "3.00",
        "yes_bid_size_fp": "2.00",
        "last": 0.41,
        "vol": 10,
        "vol24": 5,
        "oi": 1,
    }
    old = dict(row, old_ask=42)
    del old["yes_ask"]
    quiet = dict(row, yes_ask=1, no_ask=1, yes_bid=0, no_bid=0)
    examples = []
    for example in (old, quiet, row):
        try:
            check_rows(date(2030, 1, 1), [example], {})
        except SnapshotError as exc:
            examples.append(str(exc))
        else:
            examples.append("ok")
    return _summary("synthetic", [], examples=examples)


def inspect_corpus(
    folder: Path, first: date | None, last: date | None, require_depth: bool
) -> dict:
    files = corpus.corpus_files(
        folder, first.strftime("%Y%m%d") if first else "", last.strftime("%Y%m%d") if last else ""
    )
    previous = None
    issues, warnings, dates = set(), set(), set()
    markets, parents = 0, {}
    if not files:
        issues.add("no_files")
    for path in files:
        try:
            day = read_checked_day(path, parents)
        except SnapshotError as error:
            issues.add(str(error))
            continue
        if previous and (day.at.date() - previous[0]).days == 1 and len(day.rows) * 2 < previous[1]:
            warnings.add("market_drop")
        warnings.update(day.warnings)
        dates.add(day.at.date())
        markets += len(day.rows)
        previous = day.at.date(), len(day.rows)
    if dates:
        first, last = first or min(dates), last or max(dates)
    missing = (last - first).days + 1 - len(dates) if first and last else None
    if missing:
        issues.add("missing_days")
    if require_depth and "missing_depth" in warnings:
        issues.add("missing_depth")
    return _summary(
        "local",
        issues,
        warnings,
        files=len(files),
        valid_days=len(dates),
        missing_days=missing,
        markets=markets,
    )


def run_check(
    *, folder=None, start="", end="", demo=False, require_depth=False, as_json=False, out=print
) -> int:
    if demo:
        report = (
            _summary("synthetic", ["demo_only"])
            if folder is not None or start or end or require_depth
            else _demo()
        )
    else:
        try:
            first, last = date_bound(start), date_bound(end)
            if first and last and first > last:
                raise ValueError
        except ValueError:
            report = _summary("local", ["window"])
        else:
            try:
                report = inspect_corpus(
                    Path(folder or corpus.CORPUS_DIR), first, last, require_depth
                )
            except (OSError, ValueError):
                report = _summary("local", ["unreadable"])

    if as_json:
        out(json.dumps(report, sort_keys=True))
    elif demo and "examples" in report:
        out("Fictional feed check · no files or network")
        for case, code in zip(
            ("Renamed ask", "Quiet book", "Corrected record"), report["examples"]
        ):
            out(f"  {case} · {code} · {MESSAGES.get(code, 'The schema passed.')}")
    else:
        out("Snapshot review · " + ("check inputs" if report["issues"] else "format checks passed"))
        if "files" in report:
            out(
                f"  {report['files']} files · {report['valid_days']} usable days · "
                f"{report['markets']} market observations"
            )
        for kind, label in (("issues", "Review"), ("warnings", "Note")):
            for code in report[kind]:
                out(f"  {label} · {code} · {MESSAGES[code]}")
        out("This check does not verify fills, complete market coverage or profitability.")
    if set(report["issues"]) & {"demo_only", "window"}:
        return 2
    return int(bool(report["issues"]))
