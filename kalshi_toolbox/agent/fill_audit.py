"""Check every normalized fill against copies of unfiltered primary-account pages.

The command and an inspectable example are in kalshi_toolbox.agent.receipts.
Matching these two inputs cannot prove provenance, completeness or ownership.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

from kalshi_toolbox.agent import activity
from kalshi_toolbox.utils.balances import (
    exact_amounts,
    fixed_amount,
    fixed_count,
    require_whole_alias,
)
from kalshi_toolbox.utils.order_evidence import direction, order_path_id, require_primary_subaccount
from kalshi_toolbox.utils.pagination import PaginationError, evidence_cursor
from kalshi_toolbox.utils.records import stable_copy
from kalshi_toolbox.utils.strict_json import exchange_object


class _Hold(Exception):
    """Only a fixed issue code crosses the output boundary."""


class _Fill(NamedTuple):
    identity: tuple[str, str]
    direction: str
    quantity: Decimal
    price: Decimal
    fee: Decimal
    time: datetime


class _Receipt(NamedTuple):
    fill: _Fill
    exchange: int
    trade: str | None
    taker: bool | None
    request: str | None


def _utc(value):
    if not activity._UTC.fullmatch(value):
        raise ValueError
    return datetime.fromisoformat(value)


def _read_ledger(text):
    # The existing accounting pass verifies identifiers, timing, fields, cash,
    # inventory and exact decimals before we index the fill rows by ID.
    try:
        activity.review_jsonl(text)
        rows = [exchange_object(line) for line in text.removesuffix("\n").split("\n")]
        expected = {
            r["id"]: _Fill(
                (r["order_id"], r["ticker"]),
                r["book_side"],
                fixed_count(r["count_fp"]),
                fixed_amount(r["yes_price_dollars"]),
                fixed_amount(r["fee_cost"]),
                _utc(r["at"]),
            )
            for r in rows
            if r["type"] == "fill"
        }
        return rows[0]["scope"], _utc(rows[0]["at"]), _utc(rows[-1]["at"]), expected
    except (ArithmeticError, KeyError, TypeError, ValueError, RecursionError):
        raise _Hold("ledger") from None


@exact_amounts()
def _receipt(row):
    try:
        if type(row) is not dict or "subaccount_number" not in row or "error" in row:
            raise ValueError
        require_primary_subaccount(row)
        exchange = row["exchange_index"]
        if type(exchange) is not int or exchange < 0:
            raise ValueError
        ticker = order_path_id(row["ticker"])
        if row.get("market_ticker", ticker) != ticker or "book_side" not in row:
            raise ValueError
        side = "bid" if direction(row) == "yes" else "ask"
        quantity = fixed_count(row["count_fp"])
        price = fixed_amount(row["yes_price_dollars"])
        if not quantity or not 0 < price < 1 or price.as_tuple().exponent < -4:
            raise ValueError
        if "no_price_dollars" in row and fixed_amount(row["no_price_dollars"]) != 1 - price:
            raise ValueError
        require_whole_alias(row, "count", quantity, 1)
        require_whole_alias(row, "yes_price", price, 100)
        require_whole_alias(row, "no_price", 1 - price, 100)
        at = _utc(row["created_time"])
        if "ts" in row and (
            type(row["ts"]) is not int or row["ts"] != int(at.replace(microsecond=0).timestamp())
        ):
            raise ValueError
        if "is_taker" in row and type(row["is_taker"]) is not bool:
            raise ValueError
        trade = order_path_id(row["trade_id"]) if "trade_id" in row else None
        request = order_path_id(row["client_order_id"]) if "client_order_id" in row else None
        fill = _Fill(
            (order_path_id(row["order_id"]), ticker),
            side,
            quantity,
            price,
            fixed_amount(row["fee_cost"]),
            at,
        )
        return order_path_id(row["fill_id"]), _Receipt(
            fill, exchange, trade, row.get("is_taker"), request
        )
    except (ArithmeticError, KeyError, TypeError, ValueError, OSError):
        raise _Hold("execution") from None


def _cutoff(rows):
    edge = rows[0]
    if (
        edge.keys() != {"source", "scope", "trades_created_ts"}
        or edge["source"] != "cutoff"
        or edge != rows[-1]
    ):
        raise _Hold("cutoff")
    try:
        return _utc(edge["trades_created_ts"])
    except (TypeError, ValueError):
        raise _Hold("cutoff") from None


def _query(query, start, end, cursor):
    if type(query) is not dict:
        raise _Hold("query")
    if query.get("cursor", "") != cursor:
        raise _Hold("cursor")
    limit = query.get("limit", 100)
    keys = {"limit", "subaccount", "min_ts", "max_ts", "cursor"}
    if (
        query.keys() - keys
        or any(type(query.get(k)) is not int for k in ("min_ts", "max_ts", "subaccount"))
        or query["subaccount"] != 0
        or query["min_ts"] != int(start.timestamp())
        or query["max_ts"] != int(end.timestamp())
        or type(limit) is not int
        or not 1 <= limit <= 1000
    ):
        raise _Hold("query")
    return limit


def _chain(pages, start, end):
    cursor, visited, records = "", set(), {}
    for page in pages:
        if page.keys() != {"scope", "source", "query", "response"}:
            raise _Hold("pages")
        limit = _query(page["query"], start, end, cursor)
        result = page["response"]
        if type(result) is not dict or type(result.get("fills")) is not list:
            raise _Hold("pages")
        if len(result["fills"]) > limit:
            raise _Hold("query")
        try:
            cursor = evidence_cursor(result)
        except PaginationError:
            raise _Hold("cursor") from None
        if cursor in visited or "" in visited:
            raise _Hold("cursor")
        visited.add(cursor)
        if result.keys() != {"cursor", "fills"}:
            raise _Hold("pages")
        for row in result["fills"]:
            key, record = _receipt(row)
            if not start < record.fill.time < end:
                raise _Hold("window")
            if key in records:
                raise _Hold("duplicate")
            records[key] = record
    if cursor:
        raise _Hold("cursor")
    return records


class _OrderLinks:
    """A single order can fill on several dates. Keep supplied links across gaps."""

    def __init__(self):
        self.exchange: dict[str, int] = {}
        self.by_order: dict[str, str] = {}
        self.by_request: dict[str, str] = {}

    def observe(self, record: _Receipt):
        order = record.fill.identity[0]
        if self.exchange.setdefault(order, record.exchange) != record.exchange:
            raise _Hold("partition")
        if record.request is not None and (
            self.by_request.setdefault(record.request, order) != order
            or self.by_order.setdefault(order, record.request) != record.request
        ):
            raise _Hold("identity")


def _pages(text, scope, start, end, links):
    if len(text.encode("utf-8")) > activity._LIMIT:
        raise _Hold("pages")
    rows = [exchange_object(line) for line in text.removesuffix("\n").split("\n")]
    if len(rows) < 3:
        raise _Hold("cutoff")
    if any(r.get("scope") != scope for r in rows):
        raise _Hold("scope")
    cutoff = _cutoff(rows)
    # Read the same full range on both sides of a cutover. The archive
    # can overlap the current endpoint. No subsecond split is necessary.
    required = set()
    if start < cutoff:
        required.add("historical")
    if end >= cutoff:
        required.add("portfolio")
    if {r["source"] for r in rows[1:-1]} != required:
        raise _Hold("partition")
    history, recent = (
        _chain([r for r in rows[1:-1] if r["source"] == source], start, end)
        for source in ("historical", "portfolio")
    )
    for k in history.keys() & recent.keys():
        if history[k] != recent[k]:
            raise _Hold("overlap")
    combined = history | recent
    for key, record in combined.items():
        primary = history if record.fill.time < cutoff else recent
        if key not in primary:
            raise _Hold("partition")
        links.observe(record)
    return combined


def _match(ledger, pages, links):
    scope, start, end, expected = _read_ledger(ledger)
    saved = _pages(pages, scope, start, end, links)
    if expected.keys() - saved.keys():
        raise _Hold("missing")
    if saved.keys() - expected.keys():
        raise _Hold("extra")
    for key, fill in expected.items():
        actual = saved[key].fill
        for name, a, b in zip(_Fill._fields, actual, fill):
            if a != b:
                raise _Hold(name)


def _withheld(code):
    return {"status": "withheld", "coverage_verified": False, "reason": code}


def _compare_pairs(pairs) -> dict:
    """Compare already paired copies after checking continuity in activity."""
    links = _OrderLinks()
    try:
        for ledger, pages in pairs:
            _match(ledger, pages, links)
        # Quiet months still need complete pages. Never claim an empty match.
        if not links.exchange:
            raise _Hold("empty")
    except _Hold as issue:
        return _withheld(issue.args[0])
    except (ArithmeticError, AttributeError, KeyError, TypeError, ValueError, RecursionError):
        return _withheld("pages")
    return {"status": "matched", "coverage_verified": False}


def compare(ledger: str, pages: str) -> dict:
    """Return only a categorical result. No paths, identifiers, values or timestamps."""
    return _compare_pairs([(ledger, pages)])


def compare_files(ledger: Path, pages: Path) -> dict:
    """Recheck both inactive copies after parsing before releasing a match."""
    try:
        with stable_copy(ledger, activity._LIMIT) as a, stable_copy(pages, activity._LIMIT) as b:
            return compare(a.decode("utf-8-sig"), b.decode("utf-8-sig"))
    except (OSError, ValueError):
        return _withheld("input")
