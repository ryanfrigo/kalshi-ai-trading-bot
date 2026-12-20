"""Strict, local JSON interchange for the paper strategy runner."""

from __future__ import annotations

from dataclasses import fields
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Callable, TypeVar

from kalshi_toolbox.paper.books import Unavailable, read_book
from kalshi_toolbox.paper.forecasts import Forecast, Request
from kalshi_toolbox.paper.study import Outcome, Snapshot
from kalshi_toolbox.workbench import Rule

T = TypeVar("T")
MAX_LINE = 1_048_576


def _reject(_):
    raise ValueError("Expected whole numbers or fixed-point strings")


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field")
    return obj


def _load(raw: bytes) -> dict:
    item = json.loads(
        raw.decode("utf-8"), object_pairs_hook=_object, parse_float=_reject, parse_constant=_reject
    )
    if not isinstance(item, dict):
        raise ValueError("Expected a JSON object")
    return item


def _fields(data: dict, *names: str):
    if not isinstance(data, dict) or set(data) != set(names):
        raise ValueError("Unexpected or missing field")


def _when(raw) -> datetime:
    if not isinstance(raw, str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
        r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
        raw,
    ):
        raise ValueError("Expected an ISO timestamp with an offset")
    try:
        stamp = datetime.fromisoformat(raw)
        # Preserve the recorded offset, but only admit instants representable in UTC.
        stamp.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        raise ValueError("Invalid timestamp") from None
    return stamp


def snapshot(data: dict) -> Snapshot:
    _fields(data, "ticker", "event_ticker", "captured_at", "close_time", "orderbook_fp")
    _fields(data["orderbook_fp"], "yes_dollars", "no_dollars")
    issue = None
    try:
        book = read_book(data)
    except Unavailable as exc:
        issue = exc.code
        book = None
    return Snapshot(
        data["ticker"],
        data["event_ticker"],
        _when(data["captured_at"]),
        _when(data["close_time"]),
        book,
        book_issue=issue,
    )


def forecast(data: dict) -> Forecast:
    _fields(data, "ticker", "as_of", "yes_pct")
    return Forecast(data["ticker"], _when(data["as_of"]), data["yes_pct"])


def request(data: dict) -> Request:
    _fields(data, "ticker", "request_id", "requested_at", "available_at", "yes_pct", "cost_microusd")
    answer = None
    if data["available_at"] is not None or data["yes_pct"] is not None:
        answer = Forecast(data["ticker"], _when(data["available_at"]), data["yes_pct"])
    return Request(
        data["request_id"], data["ticker"], _when(data["requested_at"]),
        data["cost_microusd"], answer,
    )


def outcome(data: dict) -> Outcome:
    _fields(data, "ticker", "settlement_ts", "result")
    if data["result"] not in ("yes", "no"):
        raise ValueError("Expected yes or no")
    return Outcome(data["ticker"], _when(data["settlement_ts"]), data["result"] == "yes")


def plan(data: dict) -> tuple[Rule, int]:
    _fields(data, "format", "sample", "rule")
    if data["format"] != "kalshibot.rule.v1":
        raise ValueError("Unknown rule format")
    if type(data["sample"]) is not int or not 1 <= data["sample"] <= 6:
        raise ValueError("Unknown sample")
    _fields(data["rule"], *(f.name for f in fields(Rule)))
    return Rule(**data["rule"]), data["sample"]


def load_rows(path: Path, parse: Callable[[dict], T]) -> list[T]:
    """Reject the entire input on invalid records. No path or values in errors."""
    kind = parse.__name__
    result = []
    try:
        if not path.is_file():
            raise ValueError(f"Cannot read {kind} file")
        with path.open("rb") as source:
            while raw := source.readline(MAX_LINE + 1):
                try:
                    if len(raw) > MAX_LINE:
                        raise ValueError("Record too large")
                    result.append(parse(_load(raw)))
                except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
                    raise ValueError(f"Invalid {kind} row {len(result) + 1}") from None
    except OSError:
        raise ValueError(f"Cannot read {kind} file") from None
    if not result:
        raise ValueError(f"Empty {kind} file")
    return result


def load_rule(path: Path) -> tuple[Rule, int]:
    try:
        if not path.is_file():
            raise ValueError
        with path.open("rb") as source:
            raw = source.read(16385)
        if len(raw) > 16384:
            raise ValueError
        return plan(_load(raw))
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        raise ValueError("Expected one kalshibot.rule.v1 JSON object") from None
