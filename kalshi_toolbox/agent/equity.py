"""Offline portfolio accounting from independently verified checkpoints.

No exchange, settings, model, or persistence. Values are USD. A signed
external flow is made immediately *after* the checkpoint on its own row.
"""

from __future__ import annotations

import csv
import io
import re
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Context, Decimal, DecimalException, Underflow, localcontext
from pathlib import Path

from kalshi_toolbox.utils.records import RecordError, stable_copy

HEADER = (
    "timestamp_utc,cash,marked_positions,flow_after,contract_cash,fees,rebates,other_net,verified"
)
DEMO = (
    HEADER
    + """
2026-01-01T00:00:00Z,100,0,0,0,0,0,0,yes
2026-01-02T00:00:00Z,60,50,90,-39,1,0,0,yes
2026-01-02T12:00:00Z,180,0,-80,31,1,0,0,yes
2026-01-03T00:00:00Z,60,40,0,-40,0.10,0.05,0.05,yes
"""
)
_MAX_BYTES = 8 * 1024 * 1024
_MONEY = re.compile(r"-?[0-9]{1,17}(?:\.[0-9]{1,6})?")
_STAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")

ISSUES = {
    "input": "Use a stable, readable UTF-8 CSV copy up to 8 MiB.",
    "schema": "Use the exact checkpoint header and one complete row per observation.",
    "time": "Use increasing UTC timestamps with no gap larger than 24 hours.",
    "verified": "Every checkpoint requires independently verified marks and activity.",
    "money": "Use plain USD amounts with up to six decimals and explicit zeroes.",
    "negative": "Cash, marks, fees, rebates and cash after a withdrawal must be nonnegative.",
    "opening": "Start with positive equity, zero activity and zero opening flow.",
    "cash": "Cash differs from prior cash plus flow and all posted activity.",
    "zero": "End this measurement window when equity first reaches zero.",
    "closing": "Supply at least two checkpoints and close before any final external flow.",
    "precision": "The return is outside the supported numeric range.",
    "month": "Use YYYY-MM with checkpoints from UTC month open to next UTC month open.",
    "month_options": "Use --month with --file or --ledger. A prior file also requires --month.",
    "previous": "Check the complete preceding calendar month and its source file.",
    "continuity": "The prior closing cash and marks must match the new opening separately.",
    "ledger_input": "Use a stable, readable UTF-8 JSONL copy up to 8 MiB.",
    "ledger_schema": "Use the exact ledger fields, identifiers and fixed-point strings.",
    "sequence": "Start and end at checkpoints. Use UTC in source order.",
    "scope": "Keep one account scope and one mark policy throughout the ledger.",
    "inventory": "Compare every market and signed holding with the replayed quantities.",
    "market_spelling": "Market labels differ only by case. Check the original activity and marks.",
    "coverage": "Check the independent count of events since the previous checkpoint.",
    "duplicate": "An activity ID repeats. Preserve both copies and check the source.",
    "order": "An order ID changed market or direction. Check the original fills.",
    "settlement": "Check the settlement result, signed holding, payout and subsequent activity.",
    "ledger_link": "Check prior cash, inventory, marks, IDs and ending settlements.",
    "ledger_range": "Supply consecutive UTC months in order, up to 60 files and 8 MiB combined.",
}


class ReviewError(ValueError):
    """Fixed diagnostic without raw input, filenames or parsed amounts."""

    def __init__(self, code: str, row: int | None = None):
        super().__init__(ISSUES[code])
        self.code = code
        self.row = row


@dataclass(frozen=True)
class Checkpoint:
    time: datetime
    cash: Decimal
    mark: Decimal
    flow: Decimal
    contracts: Decimal
    fees: Decimal
    rebates: Decimal
    other: Decimal

    @property
    def equity(self) -> Decimal:
        return self.cash + self.mark

    @property
    def net_cash(self) -> Decimal:
        return self.contracts - self.fees + self.rebates + self.other


def _read_row(fields: list[str], index: int) -> Checkpoint:
    if len(fields) != 9:
        raise ReviewError("schema", index)
    if fields[-1] != "yes":
        raise ReviewError("verified", index)
    if not _STAMP.fullmatch(fields[0]):
        raise ReviewError("time", index)
    try:
        at = datetime.fromisoformat(fields[0])
    except ValueError:
        raise ReviewError("time", index) from None
    if not all(_MONEY.fullmatch(s) for s in fields[1:-1]):
        raise ReviewError("money", index)
    row = Checkpoint(at, *map(Decimal, fields[1:-1]))
    if min(row.cash, row.mark, row.fees, row.rebates, row.cash + row.flow) < 0:
        raise ReviewError("negative", index)
    return row


def _month_window(month: str) -> tuple[datetime, datetime]:
    try:
        if not isinstance(month, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}", month):
            raise ValueError
        year, number = map(int, month.split("-"))
        start = datetime(year, number, 1, tzinfo=timezone.utc)
        return start, datetime(year + (number == 12), number % 12 + 1, 1, tzinfo=timezone.utc)
    except ValueError:
        raise ReviewError("month") from None


def _calculate(rows, month: str | None, *, include_boundaries: bool = False) -> dict:
    window = _month_window(month) if month is not None else None
    if next(rows, None) != HEADER.split(","):
        raise ReviewError("schema", 1)
    first = prev = _read_row(next(rows, []), 2)
    if first.equity <= 0 or any(
        (first.flow, first.contracts, first.fees, first.rebates, first.other)
    ):
        raise ReviewError("opening", 2)

    nav = peak = Decimal(1)
    max_dd = flows = contracts = fees = rebates = other = Decimal(0)
    deposits = withdrawals = Decimal(0)
    count = 1
    for index, fields in enumerate(rows, 3):
        row = _read_row(fields, index)
        if not timedelta(0) < row.time - prev.time <= timedelta(days=1):
            raise ReviewError("time", index)
        if prev.equity == 0 or prev.equity + prev.flow <= 0:
            raise ReviewError("zero", index - 1)
        if row.cash != prev.cash + prev.flow + row.net_cash:
            raise ReviewError("cash", index)

        # End value before the next external flow / start value after the last.
        nav *= row.equity / (prev.equity + prev.flow)
        peak = max(peak, nav)
        max_dd = max(max_dd, 1 - nav / peak)
        flows += prev.flow
        if prev.flow > 0:
            deposits += prev.flow
        else:
            withdrawals -= prev.flow
        contracts += row.contracts
        fees += row.fees
        rebates += row.rebates
        other += row.other
        count += 1
        prev = row

    if count < 2 or prev.flow:
        raise ReviewError("closing", count + 1)
    if window and (first.time, prev.time) != window:
        raise ReviewError("month")
    gross = contracts + prev.mark - first.mark
    net = gross - fees + rebates + other
    if net != prev.equity - first.equity - flows:
        raise ReviewError("cash")

    def show(value: Decimal) -> str:
        # Never imply a tiny positive or negative number is a meaningful sign.
        if abs(value) < Decimal("0.0000005"):
            return "0.000000"
        return format(value, ".6f" if value.adjusted() < 24 else ".12E")

    metrics = {
        "checkpoints": count,
        "gross_contract_pnl_usd": show(gross),
        "fees_usd": show(fees),
        "rebates_usd": show(rebates),
        "other_net_usd": show(other),
        "net_pnl_usd": show(net),
        "time_weighted_return_pct": show((nav - 1) * 100),
        "max_observed_drawdown_pct": show(max_dd * 100),
    }
    if window or include_boundaries:
        metrics.update(
            opening_cash_usd=show(first.cash),
            opening_marks_usd=show(first.mark),
            opening_equity_usd=show(first.equity),
            deposits_usd=show(deposits),
            withdrawals_usd=show(withdrawals),
            contract_cash_usd=show(contracts),
            change_in_marks_usd=show(prev.mark - first.mark),
            closing_cash_usd=show(prev.cash),
            closing_marks_usd=show(prev.mark),
            closing_equity_usd=show(prev.equity),
        )
    return metrics


def review_csv(source: str, *, month: str | None = None, include_boundaries: bool = False) -> dict:
    """Verify the full series before releasing any metrics."""
    if len(source.encode("utf-8")) > _MAX_BYTES:
        raise ReviewError("input")
    try:
        # Return ratios can repeat. Keep bounded cash additions exact and
        # isolate the ratio rounding and traps from the embedding application.
        with localcontext(Context(prec=48)) as ctx:
            ctx.traps[Underflow] = True
            return _calculate(
                csv.reader(io.StringIO(source, newline=""), strict=True),
                month,
                include_boundaries=include_boundaries,
            )
    except csv.Error:
        raise ReviewError("schema") from None
    except DecimalException:
        raise ReviewError("precision") from None


@contextmanager
def _read(path: Path):
    try:
        with stable_copy(path, _MAX_BYTES) as data:
            yield data.decode("utf-8-sig")
    except (OSError, UnicodeError, RecordError):
        raise ReviewError("input") from None


def review_file(path: Path, *, month: str | None = None, previous: Path | None = None) -> dict:
    """Validate an optional preceding month before allowing any totals to escape."""
    if previous is not None and month is None:
        raise ReviewError("month_options")
    with _read(path) as data:
        metrics = review_csv(data, month=month)
        if previous is not None:
            try:
                end = _month_window(month)[0] - timedelta(days=1)
                with _read(previous) as earlier:
                    prior = review_csv(earlier, month=f"{end.year:04d}-{end.month:02d}")
            except (ReviewError, OverflowError):
                raise ReviewError("previous") from None
            if any(
                prior[f"closing_{key}_usd"] != metrics[f"opening_{key}_usd"]
                for key in ("cash", "marks")
            ):
                raise ReviewError("continuity")
    return metrics
