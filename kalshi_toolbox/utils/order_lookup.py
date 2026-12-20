"""Bounded, read-only lookup for account orders and uncertain requests."""

import re

from kalshi_toolbox.utils.account_pages import filtered_page


_HISTORICAL_ORDER_PAGES = 5
_ORDER_LOOKUP_PAGES = 10


def valid_order_id(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_-]{1,256}", value))


def order_outcome(o: dict) -> str | None:
    """Outcome ('yes'/'no') a resting order is positioned for; None if unreadable.

    Kalshi's Order schema: outcome_side ("buy-yes and sell-no produce 'yes';
    buy-no and sell-yes produce 'no'"), book_side ('bid' = yes, 'ask' = no), and
    the deprecated side + action (https://docs.kalshi.com/api-reference/orders/get-orders).
    """
    if not isinstance(o, dict):
        return None
    outcomes = set()
    if "outcome_side" in o:
        outcomes.add(str(o["outcome_side"]).lower())
    if "book_side" in o:
        book = str(o["book_side"]).lower()
        outcomes.add({"bid": "yes", "ask": "no"}.get(book))
    if "side" in o or "action" in o:
        side, action = str(o.get("side")).lower(), str(o.get("action")).lower()
        if side not in ("yes", "no") or action not in ("buy", "sell"):
            return None
        outcomes.add(side if action == "buy" else ("no" if side == "yes" else "yes"))
    if len(outcomes) != 1:
        return None
    outcome = outcomes.pop()
    return outcome if outcome in ("yes", "no") else None


async def _lookup(ticker, reads, field, expected):
    """A recovery needs one unique match and a complete, bounded search."""
    match = None
    for fetch, max_pages in reads:
        cursor = None
        seen = set()
        for _ in range(max_pages):
            rows, cursor = filtered_page(await fetch(cursor), "orders", ticker)
            for row in rows:
                if row.get(field) != expected:
                    continue
                if match is not None:
                    raise LookupError("Multiple order matches")
                match = row
            if not cursor:
                break
            if cursor in seen:
                raise LookupError("Repeated order cursor")
            seen.add(cursor)
        else:
            raise LookupError("Incomplete order history")
    if match is None:
        raise LookupError("No order evidence yet")
    return match


def _archive_read(client, ticker):
    return (
        lambda c: client.get_historical_orders(ticker, limit=1000, cursor=c),
        _HISTORICAL_ORDER_PAGES,
    )


async def find_order_by_request(coid: str, ticker: str, kalshi_client) -> dict:
    """Look in current and archived orders. Absence never clears the pending marker."""
    if not valid_order_id(coid) or not isinstance(ticker, str) or not ticker:
        raise ValueError("Invalid order request")
    reads = (
        (
            lambda c: kalshi_client.get_orders(ticker=ticker, limit=200, cursor=c),
            _ORDER_LOOKUP_PAGES,
        ),
        _archive_read(kalshi_client, ticker),
    )
    return await _lookup(ticker, reads, "client_order_id", coid)


async def archived_order(oid: str, ticker: str, kalshi_client) -> dict:
    reads = (_archive_read(kalshi_client, ticker),)
    return await _lookup(ticker, reads, "order_id", oid)
