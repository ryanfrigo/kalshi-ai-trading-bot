"""Replay normalized, fully funded $1 binary activity against independent checkpoints.

No API, settings or strategy selection. Cash amounts and marks are USD. Each
positive signed holding means YES and each negative holding means NO.
"""

from __future__ import annotations

import re
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

from kalshi_toolbox.agent.equity import HEADER, ReviewError, _month_window, review_csv
from kalshi_toolbox.utils.balances import exact_amounts, fixed_amount, fixed_count, signed_count
from kalshi_toolbox.utils.order_evidence import order_path_id
from kalshi_toolbox.utils.records import RecordError, stable_copy
from kalshi_toolbox.utils.strict_json import loads

_LIMIT = 8 * 1024 * 1024
_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?Z")
_COMMON = {"type", "at", "scope"}
_MONEY = {"id", "amount"}
_TRADE = {"id", "ticker", "fee_cost"}
_FIELDS = {
    "checkpoint": {"cash", "positions", "events", "verified", "flow_after", "mark_policy"},
    "fill": _TRADE | {"order_id", "book_side", "count_fp", "yes_price_dollars"},
    "settlement": _TRADE | {"position_fp", "result", "revenue"},
    "fee": _MONEY,
    "rebate": _MONEY,
    "adjustment": _MONEY,
}


def _signed(raw) -> Decimal:
    if isinstance(raw, str) and raw.startswith("-"):
        return -fixed_amount(raw[1:])
    return fixed_amount(raw)


def _price(raw) -> Decimal:
    price = fixed_amount(raw)
    if price > 1 or price.as_tuple().exponent < -4:
        raise ReviewError("ledger_schema")
    return price


def _positions(rows: dict) -> dict[str, tuple[Decimal, Decimal]]:
    if type(rows) is not dict:
        raise ReviewError("ledger_schema")
    positions = {}
    for ticker, row in rows.items():
        if type(row) is not dict or row.keys() != {"position_fp", "mark_dollars"}:
            raise ReviewError("ledger_schema")
        size = signed_count(row["position_fp"])
        if not size:
            raise ReviewError("inventory")
        positions[order_path_id(ticker)] = (size, _price(row["mark_dollars"]))
    return positions


def _trade(prior: Decimal, side: str, count: Decimal, yes: Decimal) -> tuple[Decimal, Decimal]:
    """Return the new signed quantity and gross cash, including a crossing of zero."""
    if side not in ("bid", "ask") or count <= 0 or not 0 < yes < 1:
        raise ReviewError("ledger_schema")
    bid = side == "bid"
    # First sell any opposing contracts, then buy only the newly opened leg.
    closed = min(count, max(-prior if bid else prior, Decimal(0)))
    paid = yes if bid else 1 - yes
    cash = closed * (1 - paid) - (count - closed) * paid
    return (prior + count if bid else prior - count), cash


@dataclass
class _Book:
    scope: str = ""
    policy: str = ""
    cash: Decimal = Decimal(0)
    positions: dict[str, Decimal] = field(default_factory=dict)
    opening: tuple = ()
    closing: tuple = ()
    ids: set[str] = field(default_factory=set)
    settled: set[str] = field(default_factory=set)
    markets: dict[str, str] = field(default_factory=dict)
    orders: dict[str, tuple[str, str]] = field(default_factory=dict)
    checkpoints: list[str] = field(default_factory=list)
    fills: int = 0
    events: int = 0
    contracts: Decimal = Decimal(0)
    fees: Decimal = Decimal(0)
    rebates: Decimal = Decimal(0)
    other: Decimal = Decimal(0)

    def remember_market(self, ticker: str) -> None:
        # Alternate spellings could hide a prior settlement or offsetting lot.
        if self.markets.setdefault(ticker.upper(), ticker) != ticker:
            raise ReviewError("market_spelling")

    def claim(self, row: dict) -> None:
        ident = order_path_id(row["id"])
        if ident in self.ids:
            raise ReviewError("duplicate")
        self.ids.add(ident)

    def apply(self, row: dict) -> None:
        self.claim(row)
        self.events += 1
        kind = row["type"]
        if kind in ("fee", "rebate", "adjustment"):
            amount = _signed(row["amount"])
            if not amount or (kind != "adjustment" and amount < 0):
                raise ReviewError("money")
            if kind == "fee":
                self.fees += amount
                self.cash -= amount
            elif kind == "rebate":
                self.rebates += amount
                self.cash += amount
            else:
                self.other += amount
                self.cash += amount
        else:
            self.apply_contract(row)
        if self.cash < 0:
            raise ReviewError("negative")

    def apply_contract(self, row: dict) -> None:
        ticker = order_path_id(row["ticker"])
        self.remember_market(ticker)
        if ticker in self.settled:
            raise ReviewError("settlement")
        prior = self.positions.get(ticker, Decimal(0))
        fee = fixed_amount(row["fee_cost"])
        if row["type"] == "fill":
            key = order_path_id(row["order_id"])
            terms = ticker, row["book_side"]
            if self.orders.setdefault(key, terms) != terms:
                raise ReviewError("order")
            quantity, gross = _trade(
                prior,
                row["book_side"],
                fixed_count(row["count_fp"]),
                _price(row["yes_price_dollars"]),
            )
            self.fills += 1
        else:
            result = row["result"]
            if (
                not prior
                or signed_count(row["position_fp"]) != prior
                or result not in ("yes", "no")
            ):
                raise ReviewError("settlement")
            gross = abs(prior) if (prior > 0) == (result == "yes") else Decimal(0)
            if gross != fixed_amount(row["revenue"]):
                raise ReviewError("settlement")
            self.settled.add(ticker)
            quantity = Decimal(0)
        if quantity:
            self.positions[ticker] = quantity
        else:
            self.positions.pop(ticker, None)
        self.cash += gross - fee
        self.fees += fee
        self.contracts += gross

    def check(self, row: dict) -> str:
        if row["verified"] is not True:
            raise ReviewError("verified")
        if type(row["events"]) is not int or row["events"] != self.events:
            raise ReviewError("coverage")
        held = _positions(row["positions"])
        for ticker in held:
            self.remember_market(ticker)
        cash = fixed_amount(row["cash"])
        policy = order_path_id(row["mark_policy"])
        self.closing = (cash, held)
        if not self.opening:
            self.opening = self.closing
            self.policy = policy
            self.cash = cash
            self.positions = {k: v[0] for k, v in held.items()}
        if policy != self.policy:
            raise ReviewError("scope")
        if cash != self.cash:
            raise ReviewError("cash")
        if {k: v[0] for k, v in held.items()} != self.positions:
            raise ReviewError("inventory")
        marks = sum((abs(q) * p for q, p in held.values()), Decimal(0))
        flow = Decimal(0)
        transfer = row["flow_after"]
        if transfer is not None:
            if type(transfer) is not dict or transfer.keys() != _MONEY:
                raise ReviewError("ledger_schema")
            self.claim(transfer)
            flow = _signed(transfer["amount"])
            if not flow:
                raise ReviewError("money")
            self.cash += flow
        values = cash, marks, flow, self.contracts, self.fees, self.rebates, self.other
        self.events = 0
        self.contracts = self.fees = self.rebates = self.other = Decimal(0)
        return ",".join((row["at"], *(format(x, "f") for x in values), "yes"))


@exact_amounts()
def _review(source: str, month: str | None) -> tuple[dict, _Book]:
    if not source:
        raise ReviewError("sequence")
    if len(source.encode("utf-8")) > _LIMIT:
        raise ReviewError("ledger_input")
    book = _Book()
    checkpoints = book.checkpoints
    locations = []
    last = kind = None
    for n, line in enumerate(source.removesuffix("\n").split("\n"), 1):
        try:
            row = loads(line)
            if type(row) is not dict or row.keys() != _COMMON | _FIELDS[row["type"]]:
                raise ReviewError("ledger_schema")
            scope = order_path_id(row["scope"])
            if n == 1:
                book.scope = scope
            if book.scope != scope:
                raise ReviewError("scope")
            previous_kind, kind = kind, row["type"]
            if not _UTC.fullmatch(row["at"]):
                raise ReviewError("sequence")
            stamp = datetime.fromisoformat(row["at"])
            if last is None:
                if kind != "checkpoint":
                    raise ReviewError("sequence")
            elif stamp < last or (stamp == last and not kind == previous_kind == "fill"):
                raise ReviewError("sequence")
            last = stamp
            if kind == "checkpoint":
                checkpoints.append(book.check(row))
                locations.append(n)
            else:
                book.apply(row)
        except ReviewError as exc:
            raise ReviewError(exc.code, n) from None
        except (KeyError, TypeError, ValueError, ArithmeticError, RecursionError):
            raise ReviewError("ledger_schema", n) from None
    if kind != "checkpoint" or len(locations) < 2:
        raise ReviewError("sequence")
    try:
        metrics = review_csv(HEADER + "\n" + "\n".join(checkpoints) + "\n", month=month)
    except ReviewError as exc:
        raise ReviewError(exc.code, locations[exc.row - 2] if exc.row else None) from None
    metrics.update(fills=book.fills, settlements=len(book.settled))
    return metrics, book


def review_jsonl(source: str, *, month: str | None = None) -> dict:
    """Release only aggregates, after all checkpoint and activity checks pass."""
    return _review(source, month)[0]


@contextmanager
def _read(path: Path):
    try:
        with stable_copy(path, _LIMIT) as data:
            yield data.decode("utf-8-sig")
    except (OSError, UnicodeError, RecordError):
        raise ReviewError("ledger_input") from None


def _link_issue(previous: _Book, current: _Book) -> str | None:
    if (previous.scope, previous.policy, previous.closing) != (
        current.scope,
        current.policy,
        current.opening,
    ):
        return "ledger_link"
    if any(previous.markets.get(key, name) != name for key, name in current.markets.items()):
        return "market_spelling"
    if not previous.ids.isdisjoint(current.ids):
        return "duplicate"
    active = {market for market, _ in current.orders.values()} | current.settled
    if not previous.settled.isdisjoint(active):
        return "settlement"
    if any(previous.orders.get(oid, terms) != terms for oid, terms in current.orders.items()):
        return "order"
    return None


def review_file(path: Path, *, month: str | None = None, previous: Path | None = None) -> dict:
    """Tie adjacent months by exact account, inventory and activity identity."""
    if previous is not None and month is None:
        raise ReviewError("month_options")
    with _read(path) as data:
        metrics, book = _review(data, month)
        if previous is not None:
            try:
                end = _month_window(month)[0] - timedelta(days=1)
                with _read(previous) as earlier:
                    _, prior = _review(earlier, f"{end.year:04d}-{end.month:02d}")
            except (ReviewError, OverflowError):
                raise ReviewError("previous") from None
            if _link_issue(prior, book):
                raise ReviewError("ledger_link")
    return metrics


def _month_names(start: str, end: str) -> list[str]:
    first = _month_window(start)[0]
    last = _month_window(end)[0]
    count = (last.year - first.year) * 12 + last.month - first.month + 1
    # All source files stay open until the last month has been checked.
    if not 1 <= count <= 60:
        raise ReviewError("ledger_range")
    months = []
    for i in range(count):
        years, month = divmod(first.month - 1 + i, 12)
        months.append(f"{first.year + years:04d}-{month + 1:02d}")
    return months


def _review_months(copies: dict[str, str], *, expected_scope: str | None = None) -> dict:
    history = None
    monthly = {}
    for name, text in copies.items():
        monthly[name], current = _review(text, name)
        if expected_scope is not None and current.scope != expected_scope:
            raise ReviewError("scope")
        if history is None:
            history = current
            continue
        issue = _link_issue(history, current)
        if issue:
            raise ReviewError(issue)
        history.ids.update(current.ids)
        history.markets.update(current.markets)
        history.settled.update(current.settled)
        history.orders.update(current.orders)
        history.closing = current.closing
        history.fills += current.fills
        # The two boundary checkpoints describe the same instant. Keep the
        # close with its activity, then continue without resetting the peak.
        history.checkpoints.extend(current.checkpoints[1:])

    if history is None:
        raise ReviewError("ledger_range")
    totals = review_csv(
        HEADER + "\n" + "\n".join(history.checkpoints) + "\n", include_boundaries=True
    )
    totals.update(fills=history.fills, settlements=len(history.settled))
    return {"months": monthly, "totals": totals}


@contextmanager
def _month_copies(directory: Path, names: list[str]):
    """Keep all requested copies open through the last check, including paired reviews."""
    try:
        root = directory.absolute()
        if root.is_symlink() or not root.is_dir():
            raise ReviewError("ledger_input")
        with ExitStack() as stack:
            copies = {}
            size = 0
            for name in names:
                data = stack.enter_context(stable_copy(root / (name + ".jsonl"), _LIMIT))
                size += len(data)
                if size > _LIMIT:
                    raise ReviewError("ledger_range")
                copies[name] = data.decode("utf-8-sig")
            yield copies
    except (OSError, UnicodeError, RecordError):
        raise ReviewError("ledger_input") from None


def review_months(directory: Path, *, start: str, end: str) -> dict:
    """Review YYYY-MM.jsonl copies for every month in the inclusive interval.

    Return private aggregates only after checking all source versions, cash,
    inventory, cross-month identity and finality. Evidence before the start
    and omitted activity cannot be inferred from the supplied files.
    """
    names = _month_names(start, end)
    with _month_copies(directory, names) as copies:
        return _review_months(copies)
