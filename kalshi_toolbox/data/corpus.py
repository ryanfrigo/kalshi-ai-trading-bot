#!/usr/bin/env python
"""Capture a daily price snapshot of active markets in public open events.

Each run writes one gzipped JSONL file per UTC day under ``data/corpus/``.
It contains snapshot prices, volume, open interest, close time and, where
provided, the parent event and fixed-point sizes at the best quotes.
Capture and settlement data are separate. A page sequence can span many
seconds. New captures use the completion time and retain the start time.
These snapshots cannot establish simultaneous availability or execution.

Idempotent per day: if today's file already exists it exits without touching
anything (pass --force to re-capture). Run it from any loop tick — a day with
two runs stays one file, a day with zero runs is simply a gap, and gaps are
honest (the backtest must tolerate them, never interpolate through them).
"""
import argparse
import asyncio
import gzip
import json
import os
import tempfile
from contextlib import aclosing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx

from kalshi_toolbox.data.snapshot import (
    SnapshotError, checked_snapshot as checked_snapshot, snapshot_rows, utc_time,
)
from kalshi_toolbox.utils.pagination import PaginationError, iter_pages
from kalshi_toolbox.utils.records import open_record, sync_directory, writer_lock
from kalshi_toolbox.utils.strict_json import loads

CORPUS_DIR = Path("data/corpus")
_EVENTS = "https://external-api.kalshi.com/trade-api/v2/events"
_MAX_PAGE_BYTES = 32 * 1024 * 1024


def _now():
    return datetime.now(timezone.utc)


def _check_age(response, now):
    try:
        stamp = parsedate_to_datetime(response.headers.get("date", ""))
        age = int(response.headers.get("age", "0"))
        if stamp.utcoffset() is not None and abs((stamp - now).total_seconds()) <= 60 and 0 <= age <= 60:
            return
    except (TypeError, ValueError, OverflowError):
        pass
    raise SnapshotError("stale")


async def fetch_snapshot(started_at: datetime, *, clock=_now, transport=None, max_pages=160) -> list[dict]:
    """One bounded pass over public events. Never authenticate or follow redirects."""
    rows, seen = [], set()
    async with httpx.AsyncClient(
        trust_env=False, follow_redirects=False, transport=transport, timeout=20
    ) as http:
        async def get_page(*, limit, cursor):
            params = {"status": "open", "limit": limit, "with_nested_markets": "true"}
            if cursor:
                params["cursor"] = cursor
                await asyncio.sleep(0.2)
            req = httpx.Request("GET", _EVENTS, params=params,
                                headers={"Accept": "application/json", "Cache-Control": "no-cache"})
            response = await http.send(req, stream=True)
            try:
                response.raise_for_status()
                data = bytearray()
                async with aclosing(response.aiter_bytes()) as blocks:
                    async for block in blocks:
                        if len(data) + len(block) > _MAX_PAGE_BYTES:
                            raise SnapshotError("oversize")
                        data.extend(block)
                _check_age(response, clock())
                try:
                    page = loads(data)
                except (ValueError, RecursionError):
                    raise SnapshotError("payload") from None
                if not isinstance(page, dict) or not isinstance(page.get("cursor"), str):
                    raise SnapshotError("cursor")
                return page
            finally:
                await response.aclose()

        page_stream = iter_pages(get_page, "events", page_size=100, max_pages=max_pages)
        async with aclosing(page_stream):
            async for events in page_stream:
                rows.extend(snapshot_rows(events, "", seen=seen))

    finished = clock()
    if (started_at.utcoffset() is None or finished.utcoffset() is None
            or finished < started_at or started_at.astimezone(timezone.utc).date()
            != finished.astimezone(timezone.utc).date()):
        raise SnapshotError("timestamp")
    # The last page was unavailable at the start. Exclude markets already closed
    # by the end of the pass, including any that closed during pagination.
    rows = [row for row in rows if utc_time(row["close"]) > finished]
    if not rows:
        raise SnapshotError("empty")
    if not any(0 < row[key] < 1 for row in rows for key in ("yes_ask", "no_ask")):
        raise SnapshotError("unquoted")
    start, end = started_at.isoformat(), finished.isoformat()
    for row in rows:
        row.update(capture_started_at=start, ts=end)
    return rows


def write_capture(path: Path, rows: list[dict], *, force: bool) -> bool:
    """Use a private temporary file. Another completed capture wins by default."""
    if not rows:
        raise ValueError("No markets to capture")
    with writer_lock(path):
        if path.exists() and not force:
            return False
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as raw:
            tmp = Path(raw.name)
            try:
                with gzip.open(raw, "wt", encoding="utf-8") as out:
                    for row in rows:
                        out.write(json.dumps(row, allow_nan=False) + "\n")
                raw.flush()
                os.fsync(raw.fileno())
                raw.close()
                tmp.replace(path)
                sync_directory(path.parent)
            finally:
                tmp.unlink(missing_ok=True)
    return True


def corpus_files(corpus_dir=CORPUS_DIR, start: str = "", end: str = ""):
    """The daily snapshot files, oldest first. ``start`` and ``end`` are YYYYMMDD, inclusive."""
    files = []
    for path in sorted(Path(corpus_dir).glob("markets_*.jsonl.gz")):
        day = path.name[len("markets_"):len("markets_") + 8]
        if (not start or day >= start) and (not end or day <= end):
            files.append(path)
    return files


def read_day(path):
    """(capture time, rows) for one snapshot file."""
    rows, size = [], 0
    with open_record(Path(path)) as raw, gzip.GzipFile(fileobj=raw) as f:
        while line := f.readline(65537):
            size += len(line)
            if len(line) > 65536 or size > 512 * 1024 * 1024:
                raise ValueError("oversize snapshot")
            if line.strip():
                row = loads(line.decode("utf-8"))
                if not isinstance(row, dict):
                    raise ValueError("invalid snapshot")
                rows.append(row)
    day = Path(path).name[len("markets_"):len("markets_") + 8]
    fallback = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
    ts = rows[0].get("ts") if rows else None
    now = datetime.fromisoformat(ts.replace("Z", "+00:00")) if ts else fallback
    return (now if now.tzinfo else now.replace(tzinfo=timezone.utc)), rows


async def main() -> int:
    ap = argparse.ArgumentParser(description="Capture daily market-price corpus")
    ap.add_argument("--force", action="store_true", help="re-capture even if today's file exists")
    ap.add_argument("--out-dir", default=str(CORPUS_DIR))
    args = ap.parse_args()

    now = _now()
    out = Path(args.out_dir) / f"markets_{now:%Y%m%d}.jsonl.gz"
    if out.exists() and not args.force:
        print("A capture exists for today. Check it with kalshi-bot corpus-check before replay.")
        return 0

    try:
        rows = await fetch_snapshot(now)
    except SnapshotError as error:
        print(f"Capture stopped ({error}). No file written. See docs/CORPUS.md.")
        return 1
    except (PaginationError, httpx.HTTPError):
        print("Incomplete public event feed. No snapshot saved.")
        return 1

    try:
        if not write_capture(out, rows, force=args.force):
            print("A concurrent capture completed first. Keeping its snapshot.")
            return 0
    except (ValueError, OSError):
        print("Could not save the snapshot. Check permissions and storage.")
        return 1
    print("Captured active markets from the public event feed. Keep the file private.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
