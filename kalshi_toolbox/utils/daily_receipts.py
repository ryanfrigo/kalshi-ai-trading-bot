"""Private write-ahead records for the daily NO limit example.

Each intent must have exactly one result before another order can be sent.
An incomplete pair survives a cancelled task or a process restart. Acknowledgement
records describe the initial response only. Later fills require separate review.
"""

from datetime import datetime, timezone
from pathlib import Path

from kalshi_toolbox.risk.risk_governor import runtime_file
from kalshi_toolbox.utils.balances import fixed_count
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
    return isinstance(value, str) and bool(value) and value == value.strip()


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
        if self.version is None:
            return
        rows = read_records(self.path)
        for row in rows:
            self._accept(row)
        if not rows or self.pending or self.version != _version(self.path):
            raise RecordError("Unresolved or changed daily receipts")

    def _accept(self, row: dict) -> None:
        client_id = row.get("client_order_id")
        if not _identifier(client_id) or not _identifier(row.get("at")):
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
            self.pending = None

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
