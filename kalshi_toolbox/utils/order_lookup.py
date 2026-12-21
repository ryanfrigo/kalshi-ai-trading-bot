"""Bounded, read-only lookup for account orders and uncertain requests."""

import re

from kalshi_toolbox.utils.account_pages import account_ticker, clean_response, filtered_page, hundredths


_HISTORICAL_ORDER_PAGES = 5
_ORDER_LOOKUP_PAGES = 10


def valid_order_id(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_-]{1,256}", value))


def check_request_id(value) -> None:
    """Client-assigned IDs are data, never URL segments. Require one for recovery."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_:+=/\-]{1,64}", value):
        raise ValueError("Invalid or missing client_order_id")


def check_create_identity(row: dict, request: dict) -> None:
    """A direct V2 reply is flat. An order ID alone cannot confirm any fills."""
    if (not clean_response(row) or not valid_order_id(row.get("order_id")) or "order" in row
            or any(key in row and row[key] != request[key] for key in ("ticker", "client_order_id"))):
        raise ValueError("Invalid order acknowledgement")
    for key, source in (("subaccount_number", "subaccount"), ("exchange_index", "exchange_index")):
        if key in row and (type(row[key]) is not int or row[key] != request.get(source, 0)):
            raise ValueError("Unconfirmed order scope")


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


async def _lookup(ticker, reads, field, expected, *, check_ids=False):
    """A recovery needs one unique match and a complete, bounded search."""
    match = None
    ids = set()
    for fetch, max_pages in reads:
        cursor = None
        seen = set()
        for _ in range(max_pages):
            rows, cursor = filtered_page(await fetch(cursor), "orders", ticker)
            for row in rows:
                if check_ids:
                    oid = row.get("order_id")
                    if not valid_order_id(oid) or oid in ids:
                        raise LookupError("Invalid or repeated order ID")
                    ids.add(oid)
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


def _current_read(client, ticker):
    return (
        lambda c: client.get_orders(ticker=ticker, limit=200, cursor=c),
        _ORDER_LOOKUP_PAGES,
    )


def _price_units(value: str) -> int:
    """YES or NO limit in ten-thousandths of a dollar."""
    if not isinstance(value, str) or not re.fullmatch(r"0\.[0-9]{1,4}", value):
        raise ValueError("Invalid order price")
    return int(value[2:].ljust(4, "0"))


def order_yes_price(row: dict) -> int:
    """Require every supplied price to describe the same limit on the YES book."""
    prices = set()
    for leg in ("yes", "no"):
        for suffix, parse in (("_price_dollars", _price_units), ("_price", hundredths)):
            key = leg + suffix
            if key in row:
                units = parse(row[key])
                if not 0 < units < 10000:
                    raise ValueError("Invalid order limit")
                prices.add(units if leg == "yes" else 10000 - units)
    if len(prices) != 1:
        raise ValueError("Missing or conflicting prices")
    return prices.pop()


async def recover_recent_order(request: dict, client) -> dict:
    """Immediate timeout check. Require one consistent order on all current pages."""
    coid = request["client_order_id"]
    check_request_id(coid)
    ticker = account_ticker(request)
    row = await _lookup(ticker, (_current_read(client, ticker),), "client_order_id", coid, check_ids=True)
    check_create_identity(row, request)
    expected = {"bid": "yes", "ask": "no"}[request["side"]]
    if order_outcome(row) != expected:
        raise LookupError("Order direction does not match")
    counts = {hundredths(row[k]) for k in ("initial_count", "initial_count_fp") if k in row}
    if counts != {hundredths(request["count"])}:
        raise LookupError("Order quantity does not match")
    if order_yes_price(row) != _price_units(request["price"]):
        raise LookupError("Order price does not match")
    return {**row, "recovered_by_client_order_id": True}


def _archive_read(client, ticker):
    return (
        lambda c: client.get_historical_orders(ticker, limit=1000, cursor=c),
        _HISTORICAL_ORDER_PAGES,
    )


async def find_order_by_request(coid: str, ticker: str, kalshi_client) -> dict:
    """Look in current and archived orders. Absence never clears the pending marker."""
    if not valid_order_id(coid) or not isinstance(ticker, str) or not ticker:
        raise ValueError("Invalid order request")
    reads = (_current_read(kalshi_client, ticker), _archive_read(kalshi_client, ticker))
    return await _lookup(ticker, reads, "client_order_id", coid)


async def archived_order(oid: str, ticker: str, kalshi_client) -> dict:
    reads = (_archive_read(kalshi_client, ticker),)
    return await _lookup(ticker, reads, "order_id", oid)
