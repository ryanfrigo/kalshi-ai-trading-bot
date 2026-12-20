"""Cooperating daily cost meters. These are local estimates, never provider limits."""

from __future__ import annotations

import math
import os
import pickle
import tempfile
from dataclasses import dataclass
from datetime import date, datetime
from fractions import Fraction
from functools import wraps
from pathlib import Path
from uuid import uuid4

from kalshi_toolbox.clients.llm_types import DailyUsageTracker
from kalshi_toolbox.clients.usage_record import (
    InvalidUsage,
    amount,
    has_pending,
    parse_usage,
    pending_path,
    usage_bytes,
)
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.utils.usage_files import replace_bytes_locked, sync_directory, writer_lock


def add_cost(previous: float, cost: float) -> float:
    """Sum decimal prices independently of the caller's arithmetic settings.

    Trackers persist floats. When the shortest stored decimal would lose
    part of a charge, take the next representable amount conservatively.
    """
    total = Fraction(str(previous)) + Fraction(str(cost))
    value = float(total)
    return math.nextafter(value, math.inf) if Fraction(str(value)) < total else value


def _blocked(today: str, limit: float) -> DailyUsageTracker:
    return DailyUsageTracker(
        date=today,
        daily_limit=limit,
        total_cost=limit if amount(limit) else 0.0,
        is_exhausted=True,
        last_exhausted_time=datetime.now(),
        unavailable=True,
    )


def _limit() -> float:
    requested = getattr(settings.trading, "daily_ai_cost_limit", None)
    return float(requested) if amount(requested) else 0.0


def _sync_limit(record: DailyUsageTracker, limit: float) -> None:
    # A previously flagged day can reopen only under a changed, valid setting.
    if limit != record.daily_limit and not record.unavailable and record.total_cost < limit:
        record.is_exhausted = False
    record.daily_limit = limit
    if record.unavailable or record.total_cost >= limit:
        record.is_exhausted = True
        if record.last_exhausted_time is None:
            record.last_exhausted_time = datetime.now()


def _encode(record: DailyUsageTracker) -> bytes:
    # Validate the exact representation that the next reader must accept.
    data = pickle.dumps(record, protocol=4)
    parse_usage(data)
    return data


def _quarantine(path: Path, data: bytes) -> None:
    """Retain invalid input privately. Never overwrite a path that changed during the read."""
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".invalid", delete=False
    ) as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    sync_directory(path.parent)
    if usage_bytes(path) != data:
        raise InvalidUsage


def _current(path: Path, today: str, limit: float) -> tuple[DailyUsageTracker, bytes | None]:
    data = usage_bytes(path)
    if data is not None:
        try:
            record = parse_usage(data)
        except InvalidUsage:
            _quarantine(path, data)
            record = _blocked(today, limit)
            replace_bytes_locked(path, _encode(record))
            return record, data
        if record.date == today:
            _sync_limit(record, limit)
            return record, data
    record = DailyUsageTracker(date=today, daily_limit=limit)
    _sync_limit(record, limit)
    return record, data


def _target(name: str) -> Path:
    path = Path(name)
    if path.parent.is_symlink():
        raise InvalidUsage
    os.makedirs(path.parent, mode=0o700, exist_ok=True)
    return path


def _writable(name: str, data: bytes | None, tracker: DailyUsageTracker) -> None:
    """Check the real destination and persist changes to the cap before use."""

    def private_open(path, flags):
        return os.open(
            path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0), 0o600
        )

    encoded = _encode(tracker)
    if data is None:
        with open(name, "xb", opener=private_open) as out:
            out.write(encoded)
            out.flush()
            os.fsync(out.fileno())
        sync_directory(Path(name).parent)
        return
    with open(name, "r+b", opener=private_open):
        pass
    if data != encoded:
        replace_bytes_locked(Path(name), encoded)


def _begin(path: Path) -> bytes:
    token = (date.today().isoformat() + " " + uuid4().hex + "\n").encode("ascii")
    fd = os.open(pending_path(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(token)
        out.flush()
        os.fsync(out.fileno())
    sync_directory(path.parent)
    return token


def _finish(path: Path, token: bytes) -> None:
    marker = pending_path(path)
    if usage_bytes(marker) != token:
        raise InvalidUsage
    marker.unlink()
    sync_directory(path.parent)


@dataclass(frozen=True, repr=False)
class Reservation:
    """One request owns the remaining allowance until it is accounted for."""

    path: Path
    token: bytes
    before: bytes
    day: str

    def check_locked(self, path: Path) -> None:
        if path.absolute() != self.path or self.day != date.today().isoformat():
            raise InvalidUsage
        observed = usage_bytes(pending_path(path))
        if observed is None:
            # A lost marker is itself a hold. Never consume a different worker's token.
            _begin(path)
            raise InvalidUsage
        if observed != self.token or usage_bytes(path) != self.before:
            raise InvalidUsage


def serialized(method):
    """Do not interleave a single client's budget checks, calls and accounting."""

    @wraps(method)
    async def run(self, *args, **kwargs):
        async with self._usage_lock:
            return await method(self, *args, **kwargs)

    return run


class DailyBudget:
    """Shared by the gateway and its legacy wrapper. The files overlap in scope."""

    usage_file: str
    daily_tracker: DailyUsageTracker
    _budget_write_failed: bool
    _initial_relative_target: Path | None = None
    _checked_target: Path | None = None

    def _usage_target(self) -> Path:
        """Reject a changed location before opening even a lock in another directory."""
        source = Path(self.usage_file)
        path = source.absolute()
        if self._checked_target is not None and path != self._checked_target:
            raise InvalidUsage
        if not source.is_absolute():
            if self._initial_relative_target is not None and path != self._initial_relative_target:
                raise InvalidUsage
            self._initial_relative_target = path
        return _target(str(path))

    def _load_daily_tracker(self, *, check: bool = False) -> DailyUsageTracker:
        today, limit = date.today().isoformat(), _limit()
        try:
            path = self._usage_target()
            with writer_lock(path):
                if has_pending(path):
                    raise InvalidUsage
                record, data = _current(path, today, limit)
                if check and not record.unavailable:
                    previous = getattr(self, "daily_tracker", None)
                    if (
                        previous is not None
                        and previous.date == today
                        and (
                            previous.unavailable
                            or record.total_cost < previous.total_cost
                            or record.request_count < previous.request_count
                        )
                    ):
                        raise InvalidUsage
                    _writable(str(path), data, record)
                    if Path(self.usage_file).absolute() != path:
                        raise InvalidUsage
                    self._checked_target = path
            if record.unavailable:
                self.logger.error("AI usage file is invalid. Check billing before any new request.")
            return record
        except (OSError, ValueError):
            self.logger.error("AI usage file unavailable. Request refused.")
            return _blocked(today, limit)

    async def _check_daily_limits(self) -> bool:
        if self._budget_write_failed:
            return False
        self.daily_tracker = self._load_daily_tracker(check=True)
        return not self.daily_tracker.is_exhausted

    def _reserve_request(self) -> Reservation | None:
        """Re-read the allowance under lock and leave a durable marker before dispatch."""
        if self._budget_write_failed:
            return None
        try:
            path = self._usage_target()
            with writer_lock(path):
                if self._checked_target != path or has_pending(path):
                    return None
                day = date.today().isoformat()
                before = usage_bytes(path)
                if before is None:
                    raise InvalidUsage
                current = parse_usage(before)
                if current.date != day or current != self.daily_tracker:
                    raise InvalidUsage
                _sync_limit(current, _limit())
                if current.is_exhausted:
                    return None
                hold = Reservation(path, _begin(path), before, day)
                # Verify the durable token and original ledger under the
                # writer lock. Preserve any conflicting state for review.
                hold.check_locked(path)
                if Path(self.usage_file).absolute() != path or _limit() != current.daily_limit:
                    _finish(path, hold.token)  # No request was issued.
                    return None
                return hold
        except (OSError, ValueError):
            self.logger.error("AI usage changed or could not be reserved. Request refused.")
            return None

    def _release_rejected(self, hold: Reservation) -> bool:
        try:
            with writer_lock(hold.path):
                hold.check_locked(hold.path)
                _finish(hold.path, hold.token)
            return True
        except (OSError, ValueError):
            self._budget_write_failed = True
            self.logger.error("AI usage could not be reconciled. Further requests refused.")
            return False

    def _update_daily_cost(
        self, cost: float, *, hold: Reservation | None = None, requests: int = 1
    ) -> None:
        """Reload and increment in the same critical section, including after a stale check."""
        if not amount(cost) or type(requests) is not int or requests < 1:
            self._budget_write_failed = True
            self.daily_tracker.is_exhausted = True
            self.logger.error("Invalid AI cost. Further requests refused.")
            return
        today, limit = date.today().isoformat(), _limit()
        prior = self.daily_tracker
        try:
            path = self._usage_target()
            with writer_lock(path):
                if hold is not None:
                    hold.check_locked(path)
                elif has_pending(path):
                    raise InvalidUsage
                current, data = _current(path, today, limit)
                if current.unavailable:
                    raise InvalidUsage
                if prior.date == today:
                    if prior.unavailable or (
                        data is not None
                        and (
                            current.total_cost < prior.total_cost
                            or current.request_count < prior.request_count
                        )
                    ):
                        raise InvalidUsage
                    if data is None:
                        current.total_cost = prior.total_cost
                        current.request_count = prior.request_count
                current.total_cost = add_cost(current.total_cost, cost)
                current.request_count += requests
                _sync_limit(current, limit)
                token = hold.token if hold is not None else _begin(path)
                replace_bytes_locked(path, _encode(current))
                _finish(path, token)
                self._checked_target = path
                self.daily_tracker = current
        except (OSError, ValueError):
            # Keep the local charge. A pending marker stops a later process as well.
            prior.total_cost = add_cost(prior.total_cost, cost)
            prior.request_count += requests
            prior.is_exhausted = True
            self._budget_write_failed = True
            self.logger.error("AI usage write failed. Further requests refused.")
