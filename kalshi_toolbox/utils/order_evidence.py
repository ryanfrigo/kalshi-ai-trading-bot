"""Identity and fixed-point checks for exchange evidence. No order operations."""

import re
from contextlib import aclosing
from copy import deepcopy
from decimal import Decimal

from kalshi_toolbox.utils.account_scope import (
    require_primary as require_primary,
    require_primary_subaccount as require_primary_subaccount,
)
from kalshi_toolbox.utils.balances import exact_amounts, fixed_amount, fixed_count, signed_count
from kalshi_toolbox.utils.order_values import execution_prices, require_order_units
from kalshi_toolbox.utils.pagination import iter_pages, successful_read
from kalshi_toolbox.utils.records import same_records

TERMINAL = ("executed", "canceled", "expired")
HISTORICAL_ORDER_PAGES = 5


def identifier(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or not value.isprintable()
        or any(ch.isspace() for ch in value)
    ):
        raise ValueError("invalid identifier")
    return value


def checked_fill_id(fill_id: object, trade_id: object) -> str:
    """Both portfolio endpoints define trade_id as a legacy name for fill_id.

    https://docs.kalshi.com/api-reference/portfolio/get-fills.md
    https://docs.kalshi.com/api-reference/historical/get-historical-fills.md
    """
    key = identifier(fill_id)
    if identifier(trade_id) != key:
        raise ValueError("conflicting fill IDs")
    return key


def order_path_id(value: object) -> str:
    """A remote identifier must be one opaque URL path segment."""
    oid = identifier(value)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", oid) or oid.startswith("coid:"):
        raise ValueError("invalid exchange order ID")
    return oid


def _require_read(row: object) -> dict:
    if not isinstance(row, dict) or not successful_read(row):
        raise ValueError("incomplete order read")
    require_primary(row)
    return row


def checked_order_response(response: dict, oid: str) -> dict:
    """Validate a single primary-account GET before callers unwrap the order.

    Treat any duplicate order terms in the envelope as additional evidence.
    A body flag cannot simulate the HTTP 404 required for archive fallback.
    """
    _require_read(response)
    order = _require_read(response.get("order"))
    if order.get("order_id") != order_path_id(oid):
        raise ValueError("wrong order in response")
    for field in (
        "order_id", "client_order_id", "ticker", "market_ticker", "status",
        "book_side", "outcome_side", "side", "action", "type", "time_in_force",
        "expiration_time", "reduce_only", "post_only", "cancel_order_on_pause",
        "initial_count", "fill_count", "remaining_count",
        "initial_count_fp", "fill_count_fp", "remaining_count_fp",
        "yes_price", "no_price", "yes_price_dollars", "no_price_dollars",
        "maker_fees_dollars", "taker_fees_dollars", "maker_fill_cost_dollars",
        "taker_fill_cost_dollars", "average_fill_price", "average_fee_paid",
    ):
        if field in response and (
            field not in order or type(response[field]) is not type(order[field])
            or response[field] != order[field]
        ):
            raise ValueError("conflicting response terms")
    return response


def requested_direction(row: dict) -> str:
    side, action = row.get("side"), row.get("action")
    if side not in ("yes", "no") or action not in ("buy", "sell"):
        raise ValueError("missing direction")
    return side if action == "buy" else {"yes": "no", "no": "yes"}[side]


def direction(row: dict) -> str:
    # https://docs.kalshi.com/getting_started/order_direction
    # Read legacy fields only on exports without the canonical pair.
    if "outcome_side" not in row and "book_side" not in row:
        return requested_direction(row)
    side = row.get("book_side")
    book = {"bid": "yes", "ask": "no"}.get(side) if isinstance(side, str) else None
    outcome = row.get("outcome_side", book)
    if (
        not isinstance(outcome, str)
        or outcome not in ("yes", "no")
        or ("book_side" in row and book != outcome)
    ):
        raise ValueError("invalid direction")
    return outcome


def position_size(row: dict, ticker: str) -> Decimal:
    """One signed fixed-point position in the expected market and partition."""
    require_primary(row)
    if row.get("ticker") != identifier(ticker) or row.get("market_ticker", ticker) != ticker:
        raise ValueError("wrong position market")
    size = signed_count(row.get("position_fp"))
    if "position" in row:
        old = row["position"]
        if type(old) not in (str, int) or signed_count(str(old)) != size:
            raise ValueError("conflicting position counts")
    return size


def verify_identity(order: dict, ticker: str, side: str, action: str) -> str:
    """Require the intended economic direction in the default account partition."""
    _require_read(order)
    if order["ticker"] != identifier(ticker) or order.get("market_ticker", ticker) != ticker:
        raise ValueError("wrong market")
    if direction(order) != requested_direction({"action": action, "side": side}):
        raise ValueError("wrong exposure")
    return order_path_id(order["order_id"])


@exact_amounts()
def verify_quantity(order: dict, maximum: Decimal, *, allow_resting: bool = False) -> Decimal:
    """Reject inconsistent terminal states. A canceled order may have a partial fill."""
    require_order_units(order)
    status = order["status"]
    if status not in TERMINAL and not (allow_resting and status == "resting"):
        raise ValueError("unverified order status")
    filled = fixed_count(order["fill_count_fp"])
    if not 0 <= filled <= maximum or maximum <= 0 or (status == "executed" and not filled):
        raise ValueError("unverified fill quantity")
    if not filled:
        for key in ("maker_fill_cost_dollars", "taker_fill_cost_dollars",
                    "maker_fees_dollars", "taker_fees_dollars"):
            if key in order and fixed_amount(order[key]):
                raise ValueError("cost or fees without a fill")
    initial = maximum
    if "initial_count_fp" in order:
        initial = fixed_count(order["initial_count_fp"])
        if not filled <= initial <= maximum or initial == 0:
            raise ValueError("unverified initial quantity")
    if status == "resting" and filled >= initial:
        raise ValueError("a fully filled order cannot still be resting")
    if "remaining_count_fp" in order:
        remaining = fixed_count(order["remaining_count_fp"])
        if filled + remaining > initial or (status in TERMINAL and remaining):
            raise ValueError("unverified remaining quantity")
    return filled


@exact_amounts()
def side_limit(order: dict, side: str) -> Decimal:
    """Limit on the original leg, excluding fills with contradictory leg prices."""
    if side not in ("yes", "no") or f"{side}_price_dollars" not in order:
        raise ValueError("missing order price")
    yes, no = execution_prices(order)
    price = yes if side == "yes" else no
    if price is None:
        raise ValueError("missing order price")
    return price


@exact_amounts()
def terminal_snapshot(order: dict) -> dict[str, str]:
    """Persist the observed amounts for comparison on later reconciliation passes."""
    if order["status"] not in TERMINAL:
        raise ValueError("nonterminal receipt")
    result = {"status": order["status"]}
    for field in ("fill_count_fp", "initial_count_fp", "remaining_count_fp"):
        if field in order:
            result[field] = format(fixed_count(order[field]).normalize(), "f")
    for field in ("yes_price_dollars", "no_price_dollars", "maker_fill_cost_dollars",
                  "taker_fill_cost_dollars", "maker_fees_dollars", "taker_fees_dollars",
                  "average_fill_price"):
        if field in order and order[field] is not None:
            result[field] = format(fixed_amount(order[field]).normalize(), "f")
    return result


async def find_order_by_request(coid: str, ticker: str, client) -> dict | None:
    """Exhaust both sources. Check request → order and order → request."""
    identifier(coid)
    identifier(ticker)
    found = None
    elsewhere = set()
    for fetch, size, pages in (
        (client.get_orders, 200, 10),
        (client.get_historical_orders, 1000, HISTORICAL_ORDER_PAGES),
    ):
        page_stream = iter_pages(fetch, "orders", ticker=ticker, page_size=size, max_pages=pages)
        async with aclosing(page_stream):
            async for rows in page_stream:
                for order in rows:
                    if not isinstance(order, dict) or not successful_read(order):
                        raise ValueError("invalid order row")
                    if order.get("client_order_id") != coid:
                        # Manual orders may have no request ID. The same exchange
                        # order may not double as evidence for our request.
                        if order.get("order_id") is not None:
                            elsewhere.add(identifier(order["order_id"]))
                        continue
                    identifier(order["order_id"])
                    require_primary(order)
                    if found is not None and not same_records([order], [found]):
                        raise LookupError("conflicting order receipts")
                    found = deepcopy(order)
    if found is not None:
        # Finish both histories before accepting an ID for a detail lookup.
        oid = order_path_id(found["order_id"])
        if oid in elsewhere:
            raise LookupError("conflicting order ownership")
    return found


@exact_amounts()
def verify_submission(order: dict, submitted: dict) -> None:
    """Require a recovered GET to describe the exact YES-leg order sent."""
    if not isinstance(submitted, dict):
        raise ValueError("invalid submitted order")
    require_primary(submitted)
    if order["client_order_id"] != identifier(submitted["client_order_id"]):
        raise ValueError("wrong request")
    action = {"bid": "buy", "ask": "sell"}[submitted["side"]]
    verify_identity(order, submitted["ticker"], "yes", action)
    if side_limit(order, "yes") != fixed_amount(submitted["price"]):
        raise ValueError("order limit changed")
    tif = submitted["time_in_force"]
    if ("time_in_force" in order and order["time_in_force"] != tif) or (
        "reduce_only" in order and order["reduce_only"] is not submitted.get("reduce_only", False)
    ):
        raise ValueError("order conditions changed")
    requested = fixed_count(submitted["count"])
    if fixed_count(order["initial_count_fp"]) != requested:
        raise ValueError("order quantity changed")
    filled = verify_quantity(order, requested, allow_resting=tif == "good_till_canceled")
    remaining = fixed_count(order["remaining_count_fp"])
    if order["status"] in {"executed", "resting"} and filled + remaining != requested:
        raise ValueError("unverified order quantity")


@exact_amounts()
def verify_progress(listing: dict, detail: dict, maximum: Decimal, total: Decimal, side: str) -> None:
    """A detail read can advance a resting order. It cannot rewrite a terminal one."""
    require_order_units(listing)
    require_order_units(detail)
    prior_status = listing.get("status")
    if "status" in listing and prior_status not in (*TERMINAL, "resting"):
        raise ValueError("unverified earlier status")
    if prior_status in TERMINAL and prior_status != detail["status"]:
        raise ValueError("conflicting terminal statuses")
    initial = fixed_count(listing["initial_count_fp"]) if "initial_count_fp" in listing else maximum
    if not 0 < initial <= maximum or total > initial:
        raise ValueError("conflicting order sizes")
    if "initial_count_fp" in detail:
        size = fixed_count(detail["initial_count_fp"])
        if "initial_count_fp" in listing and size != initial:
            raise ValueError("order size changed")
        initial = size
    if "fill_count_fp" in listing:
        earlier = fixed_count(listing["fill_count_fp"])
        if earlier > total or (prior_status in TERMINAL and earlier != total):
            raise ValueError("conflicting fill totals")
        if prior_status == "resting" and earlier >= initial:
            raise ValueError("fully filled resting order")
    if "remaining_count_fp" in listing:
        remaining = fixed_count(listing["remaining_count_fp"])
        earlier = fixed_count(listing["fill_count_fp"])
        if (not total <= earlier + remaining <= initial or (prior_status in TERMINAL and remaining)
                or (prior_status == "resting" and not remaining)):
            raise ValueError("conflicting remaining quantity")
    if any(key in listing for key in ("yes_price_dollars", "no_price_dollars")):
        if side_limit(listing, side) != side_limit(detail, side):
            raise ValueError("conflicting order limits")
