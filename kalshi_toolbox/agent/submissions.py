"""Write ahead for guarded orders sharing one local decision journal.

No network calls, no retries and no lock held while waiting for the exchange.
This only detects competing writers using this journal. It cannot reserve funds
across different ledgers, processes that ignore the lock, or a manual account.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from kalshi_toolbox.agent import request_index
from kalshi_toolbox.agent.journal import (
    DEFAULT_JOURNAL_PATH, compatible_with_account, is_pending, is_rejection,
)
from kalshi_toolbox.agent.order_terms import verify_saved_terms, verify_voided_terms
from kalshi_toolbox.risk.risk_governor import DispatchState, runtime_file
from kalshi_toolbox.utils.order_evidence import identifier, requested_direction, require_primary
from kalshi_toolbox.utils.position_book import checked_ticker
from kalshi_toolbox.utils.records import (
    RecordError, append_locked, read_records, replace_records, same_records, writer_lock,
)


class SubmissionHold(RecordError):
    """Fixed refusal code, safe to surface without the underlying private data."""


def _check_permissions(path: Path) -> None:
    if not request_index.private_file(path):
        raise SubmissionHold("journal_not_private")


def _ids(rows: list[dict], key: str) -> set[str]:
    values = [identifier(row[key]) for row in rows if row.get(key) is not None]
    if len(set(values)) != len(values):
        raise SubmissionHold("journal_conflict")
    return set(values)


def read_submission_rows(path: Path, *, stop_if_pending: bool = False) -> list[dict]:
    """Treat a new journal as empty only if no prior requests are indexed."""
    unchanged = request_index.watch_pair(path)
    _check_permissions(path)
    rows = read_records(path)
    if stop_if_pending and any(map(unresolved, rows)):
        raise SubmissionHold("pending_order")
    _check_permissions(request_index.index_path(path))
    try:
        request_index.verify(path, rows)
    except RecordError:
        raise SubmissionHold("journal_conflict") from None
    if not unchanged():
        raise SubmissionHold("journal_changed")
    return rows


def unresolved(row: dict) -> bool:
    return is_pending(row) or row.get("order_outcome") == "outcome_unknown"


def validate_claims(rows: list[dict], *, allow_open: bool) -> None:
    """Check all claims, including rejected requests and orders with zero fills.

    Callers must handle unresolved requests separately. An acknowledgement alone
    can establish an outstanding request but cannot explain a held position.
    """
    _ids(rows, "order_id")
    _ids(rows, "client_order_id")
    for row in rows:
        require_primary(row)
        ticker = identifier(row.get("ticker"))
        if not compatible_with_account(row) or row.get("market_ticker", ticker) != ticker:
            raise SubmissionHold("journal_conflict")
        if "client_order_id" in row:
            identifier(row["client_order_id"])
        if unresolved(row):
            continue
        requested_direction(row)
        if is_rejection(row):
            if "original_count" in row or "requested_price" in row:
                raise SubmissionHold("journal_conflict")
            continue
        if (not row.get("order_id") or row.get("status") is not None
                or row.get("order_outcome") is not None):
            raise SubmissionHold("journal_conflict")
        try:
            if row.get("voided") is True:
                verify_voided_terms(row)
            else:
                verify_saved_terms(row, allow_open=allow_open)
        except (KeyError, TypeError, ValueError, OSError, ArithmeticError):
            raise SubmissionHold("journal_conflict") from None


@dataclass(frozen=True)
class SubmissionJournal:
    path: Path
    before: list[dict]
    runtime: tuple[Path, Path]

    @classmethod
    def snapshot(cls, custom_path: str | None) -> "SubmissionJournal":
        """Take a strict baseline before any asynchronous balance or position read."""
        runtime = DispatchState.locations()
        path = runtime_file(DEFAULT_JOURNAL_PATH, custom_path).absolute()
        rows = read_submission_rows(path, stop_if_pending=True)
        validate_claims(rows, allow_open=True)
        return cls(path, rows, runtime)

    def reserve(self, pending: dict, *, policy_check: Callable[[], bool] | None = None) -> None:
        """Sync the exact intent before allowing one attempt. A crash leaves a hold."""
        coid = identifier(pending["client_order_id"])
        if not is_pending(pending) or coid in _ids(self.before, "client_order_id"):
            raise SubmissionHold("journal_conflict")
        with writer_lock(self.path):
            if self.runtime != DispatchState.locations():
                raise SubmissionHold("runtime_changed")
            unchanged = request_index.watch_pair(self.path)
            if not same_records(read_submission_rows(self.path, stop_if_pending=True), self.before):
                raise SubmissionHold("journal_changed")
            if policy_check is not None and policy_check() is not True:
                raise SubmissionHold("policy_changed")
            # The policy read can block on disk while paths or their contents change.
            if self.runtime != DispatchState.locations():
                raise SubmissionHold("runtime_changed")
            if not unchanged():
                raise SubmissionHold("journal_changed")
            if pending.get("submission_route") == "simulation":
                # Replay stages and retires each request in an isolated directory.
                append_locked(self.path, [pending])
                return
            pending["request_index"] = 1
            append_locked(self.path, [pending])
            append_locked(request_index.index_path(self.path), [request_index.entry(pending)])
            if not same_records(read_submission_rows(self.path), [*self.before, pending]):
                raise SubmissionHold("journal_changed")

    def reserved(self, pending: dict, *, policy_check: Callable[[], bool] | None = None) -> bool:
        """Recheck the complete local reservation after waits, before transport."""
        with writer_lock(self.path):
            unchanged = request_index.watch_pair(self.path)
            if not same_records(read_submission_rows(self.path), [*self.before, pending]):
                return False
            # The client verifies the runtime with the other risk files immediately after this.
            return (policy_check is None or policy_check() is True) and unchanged()

    def finish(self, pending: dict, order_id: str | None, *, reduce_only_ioc: bool = False) -> None:
        """Bind an acknowledgement, or mark a definitive rejection without a fill."""
        try:
            unchanged = request_index.watch_pair(self.path)
            rows = read_submission_rows(self.path)
        except SubmissionHold:
            raise
        except RecordError:
            raise SubmissionHold("journal_conflict") from None
        index = len(self.before)
        if not same_records(rows[:index + 1], [*self.before, pending]):
            raise SubmissionHold("journal_changed")
        # An unrelated append can coexist with an acknowledgement. Never accept
        # rewritten history or use a new claim to clear the original request.
        extra = rows[index + 1:]
        try:
            _ids(rows, "client_order_id")
            orders = _ids(rows, "order_id")
            if extra:
                validate_claims(extra, allow_open=True)
                market = checked_ticker(pending["ticker"]).upper()
                if order_id is None or any(
                    unresolved(row) or checked_ticker(row["ticker"]).upper() == market
                    for row in extra
                ):
                    raise SubmissionHold("journal_changed")
        except SubmissionHold:
            raise
        except (ValueError, KeyError, TypeError):
            raise SubmissionHold("journal_conflict") from None
        if order_id is None:
            updated = dict(pending, status="rejected", order_outcome="rejected", voided=True,
                           voided_reason="order rejected")
        else:
            if identifier(order_id) in orders:
                raise SubmissionHold("journal_conflict")
            if reduce_only_ioc is not pending.get("reduce_only_ioc", False):
                raise SubmissionHold("journal_conflict")
            updated = {k: v for k, v in pending.items() if k not in ("status", "order_outcome")}
            updated["order_id"] = order_id
            if reduce_only_ioc:
                if (reduce_only_ioc is not True or pending.get("action") != "sell"
                        or "expiration_ts" in pending):
                    raise SubmissionHold("journal_conflict")
        after = rows.copy()
        after[index] = updated
        try:
            replace_records(self.path, after, expected=rows, unchanged=unchanged)
        except RecordError:
            # A conflict cannot safely bind the response to this reservation.
            # Keep storage failures separate from an inconsistent request.
            raise SubmissionHold("journal_changed") from None
