"""Private write-ahead records for the daily NO limit example.

Each intent must have exactly one result before another order can be sent.
An incomplete pair survives a cancelled task or a process restart. Acknowledgement
records describe the initial response only. Later fills require separate review.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from kalshi_toolbox.risk.risk_governor import runtime_file
from kalshi_toolbox.utils.balances import exact_amounts, fixed_count
from kalshi_toolbox.utils.exposure import reported_contracts, reported_limit, resting_terms
from kalshi_toolbox.utils.order_evidence import identifier
from kalshi_toolbox.utils.records import RecordError, append_locked, read_records, writer_lock


def _version(path: Path) -> tuple | None:
    if path.is_symlink():
        raise RecordError("Unexpected daily receipts link")
    try:
        source = path.stat()
    except FileNotFoundError:
        return None
    if not path.is_file() or not source.st_size:
        raise RecordError("Empty or invalid daily receipts")
    return source.st_dev, source.st_ino, source.st_size, source.st_mtime_ns


def _identifier(value: object) -> bool:
    try:
        identifier(value)
    except ValueError:
        return False
    return True


def _validate_intent(row: dict) -> None:
    limit, count = row.get("no_limit_cents"), row.get("count")
    if not (
        row.get("state") == "intent"
        and _identifier(row.get("ticker"))
        and type(limit) is int
        and 1 <= limit <= 99
        and type(count) is int
        and count > 0
    ):
        raise RecordError("Invalid daily intent")


def _validate_result(row: dict, intent: dict, orders: set[str]) -> None:
    if row.get("client_order_id") != intent["client_order_id"]:
        raise RecordError("Unmatched daily order result")
    if row.get("state") == "rejected":
        if "order_id" in row or "fill_count" in row:
            raise RecordError("Inconsistent daily rejection")
        return
    order = row.get("order_id")
    if (
        row.get("state") != "acknowledged"
        or not _identifier(order)
        or order in orders
        or fixed_count(row.get("fill_count")) > intent["count"]
    ):
        raise RecordError("Invalid daily acknowledgement")
    orders.add(order)


@dataclass(frozen=True, repr=False)
class _Acknowledged:
    request: str
    ticker: str
    count: int
    no_limit_cents: int
    first_fill: Decimal


class DailyReceipts:
    """Read once before fetching holdings, then compare under lock at each append.

    Do not hold the file lock across an await. A concurrent writer changes the
    version and invalidates the older plan even if its own order has finished.
    Opening a log for checkup never creates a file or directory.
    """

    def __init__(self):
        self.path = runtime_file("daily_orders.jsonl")
        self.version = _version(self.path)
        self.pending = None
        self.requests: set[str] = set()
        self.orders: set[str] = set()
        # Index only the terms needed to compare subsequent open orders.
        self._accepted: dict[str, _Acknowledged] = {}
        if self.version is None:
            return
        rows = read_records(self.path)
        for row in rows:
            self._accept(row)
        if not rows or self.pending or self.version != _version(self.path):
            raise RecordError("Unresolved or changed daily receipts")

    def _accept(self, row: dict) -> None:
        client_id = row.get("client_order_id")
        if not _identifier(client_id) or not isinstance(row.get("at"), str):
            raise RecordError("Missing daily receipt identity")
        if datetime.fromisoformat(row["at"]).tzinfo is None:
            raise RecordError("Missing daily receipt timezone")
        if self.pending is None:
            _validate_intent(row)
            if client_id in self.requests:
                raise RecordError("Repeated daily request")
            self.requests.add(client_id)
            self.pending = row
        else:
            _validate_result(row, self.pending, self.orders)
            if row["state"] == "acknowledged":
                self._accepted[row["order_id"]] = _Acknowledged(
                    client_id, self.pending["ticker"], self.pending["count"],
                    self.pending["no_limit_cents"], fixed_count(row["fill_count"]),
                )
            self.pending = None

    @exact_amounts()
    def conflicts_with_resting(self, row: dict) -> bool:
        """An acknowledgment can remain open. Check the original size and first fill."""
        request = row.get("client_order_id")
        terms = self._accepted.get(row["order_id"])
        if terms is None:
            # A known request was rejected or acknowledged under another ID.
            return request in self.requests
        if row["ticker"] != terms.ticker or (request is not None and request != terms.request):
            return True
        outcome, left = resting_terms(row)
        if outcome is not None and outcome != "no":
            return True
        yes = reported_limit(row, "yes")
        no = reported_limit(row, "no")
        if yes is not None and yes * 100 != 100 - terms.no_limit_cents:
            return True
        if no is not None and no * 100 != terms.no_limit_cents:
            return True
        current = reported_contracts(row, "fill_count")
        initial = reported_contracts(row, "initial_count")
        if current is not None and current < terms.first_fill:
            return True
        if initial is not None and initial > terms.count:
            return True
        size = initial if initial is not None else terms.count
        return left + (terms.first_fill if current is None else current) > size

    def _append(self, **fields) -> None:
        row = dict(at=datetime.now(timezone.utc).isoformat(), **fields)
        with writer_lock(self.path):
            if self.version != _version(self.path):
                raise RecordError("Daily receipts changed during account read")
            self._accept(row)
            append_locked(self.path, [row])
            self.version = _version(self.path)

    def begin(self, client_id: str, ticker: str, count: int, limit: int) -> None:
        self._append(
            state="intent",
            client_order_id=client_id,
            ticker=ticker,
            count=count,
            no_limit_cents=limit,
        )

    def reject(self, client_id: str) -> None:
        self._append(state="rejected", client_order_id=client_id)

    def acknowledge(self, client_id: str, order_id: str, filled: str) -> None:
        self._append(
            state="acknowledged",
            client_order_id=client_id,
            order_id=order_id,
            fill_count=filled,
        )
