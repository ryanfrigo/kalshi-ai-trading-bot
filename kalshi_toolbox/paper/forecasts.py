"""Timestamped answers and optional, itemized model use for offline studies."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import re
from typing import Iterable, Iterator


def validate_ticker(ticker: str) -> None:
    if not isinstance(ticker, str) or not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{0,127}", ticker):
        raise ValueError("Invalid ticker")


def identity(ticker: str, at: datetime) -> None:
    validate_ticker(ticker)
    if not isinstance(at, datetime) or at.utcoffset() is None:
        raise ValueError("Expected a timezone-aware timestamp")


@dataclass(frozen=True)
class Forecast:
    ticker: str
    at: datetime
    yes_pct: int

    def __post_init__(self):
        identity(self.ticker, self.at)
        if type(self.yes_pct) is not int or not 0 <= self.yes_pct <= 100:
            raise ValueError("Expected a whole YES percentage between 0 and 100")


@dataclass(frozen=True)
class Request:
    """One attempt. An unanswered call can still incur a charge."""

    request_id: str
    ticker: str
    at: datetime
    cost_microusd: int
    answer: Forecast | None

    def __post_init__(self):
        identity(self.ticker, self.at)
        if not isinstance(self.request_id, str) or not re.fullmatch(
            r"[a-zA-Z0-9_-]{1,128}", self.request_id
        ):
            raise ValueError("Invalid request ID")
        if type(self.cost_microusd) is not int or not 0 <= self.cost_microusd <= 10**12:
            raise ValueError("Invalid request cost")
        if self.answer is not None and (
            not isinstance(self.answer, Forecast)
            or self.answer.ticker != self.ticker
            or self.answer.at < self.at
        ):
            raise ValueError("Invalid request response")


@dataclass(frozen=True)
class RequestLog:
    """Iterate only usable answers. Keep all attempts for billing, even on an empty split."""

    attempts: tuple[Request, ...]

    def __post_init__(self):
        rows = tuple(self.attempts)
        if not all(isinstance(r, Request) for r in rows):
            raise ValueError("Invalid request log")
        if len({r.request_id for r in rows}) != len(rows):
            raise ValueError("Duplicate request ID")
        object.__setattr__(self, "attempts", rows)

    def __iter__(self) -> Iterator[Forecast]:
        return (r.answer for r in self.attempts if r.answer is not None)


def collect(rows: Iterable[Forecast]) -> RequestLog | list[Forecast]:
    """Materialize a one-shot source without losing charges on replay."""
    return rows if isinstance(rows, RequestLog) else list(rows)
