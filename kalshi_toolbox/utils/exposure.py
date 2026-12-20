"""Consistent market, quantity and commitment checks for portfolio reads."""

import hashlib
import json
from contextlib import aclosing
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal

from kalshi_toolbox.utils.balances import fixed_amount, fixed_count, money_math, require_whole_alias
from kalshi_toolbox.utils.order_evidence import (
    direction,
    identifier,
    order_path_id,
    position_size,
    require_primary,
)
from kalshi_toolbox.utils.order_values import (
    reported_contracts as reported_contracts,
    reported_limit as reported_limit,
    resting_prices as resting_prices,
)
from kalshi_toolbox.utils.pagination import MAX_PAGES, fetch_all_pages, iter_pages, successful_read


def check_market_spelling(spellings: dict[str, str], value: object) -> str:
    """Detect aliases across pages and endpoints. Keep the original for every lookup."""
    ticker = identifier(value)
    if spellings.setdefault(ticker.upper(), ticker) != ticker:
        raise ValueError("Inconsistent market spelling")
    return ticker


def matches_market(row: dict, ticker: str) -> bool:
    """Reject unidentified and contradictory rows before filtering by market."""
    if not isinstance(row, dict):
        raise ValueError("unidentified portfolio row")
    market = identifier(row.get("ticker"))
    if row.get("market_ticker", market) != market:
        raise ValueError("conflicting portfolio market")
    if market != identifier(ticker):
        if market.upper() == ticker.upper():
            raise ValueError("Inconsistent market spelling")
        return False
    require_primary(row)
    return True


def position_for(rows: list[dict], ticker: str) -> dict | None:
    matched = [row for row in rows if matches_market(row, ticker)]
    if len(matched) > 1:
        raise ValueError("duplicate market position")
    return matched[0] if matched else None


def holding_quantity(row: dict, ticker: str) -> Decimal:
    """Read a signed quantity from a current position or legacy cost record."""
    if "position_fp" not in row and type(row.get("position")) in (str, int):
        row = dict(row, position_fp=str(row["position"]))
    return position_size(row, ticker)


def holding_cost(row: dict, ticker: str) -> tuple[Decimal, Decimal]:
    """Absolute count and dollar basis for an entry cap. Use face value if absent."""
    size = holding_quantity(row, ticker).copy_abs()
    basis = size
    if "market_exposure_dollars" in row:
        basis = fixed_amount(row["market_exposure_dollars"])
    if "market_exposure" in row:
        old = row["market_exposure"]
        context = money_math()
        if type(old) is not int or old < 0 or old > context.multiply(size, 100):
            raise ValueError("invalid legacy position cost")
        if "market_exposure_dollars" in row and int(context.multiply(basis, 100)) != old:
            raise ValueError("conflicting position costs")
    if basis > size:
        raise ValueError("invalid position cost")
    return size, basis


def resting_terms(row: dict) -> tuple[str | None, Decimal]:
    """Both canonical directions must agree. Legacy rows may have no direction."""
    require_primary(row)
    # Legacy snapshots can omit the ID. A supplied ID must work for
    # independent order detail reads, even on another market.
    if "order_id" in row:
        order_path_id(row["order_id"])
    if row.get("status", "resting") != "resting":
        raise ValueError("unexpected order state")
    left = reported_contracts(row, "remaining_count")
    initial = reported_contracts(row, "initial_count")
    filled = reported_contracts(row, "fill_count")
    if not left or (initial is not None and money_math().add(left, filled or 0) > initial):
        raise ValueError("inconsistent resting quantity")
    if not any(k in row for k in ("book_side", "outcome_side", "side", "action")):
        return None, left
    try:
        return direction(row), left
    except (TypeError, KeyError):
        raise ValueError("invalid order direction") from None


def resting_cost(row: dict) -> tuple[Decimal, Decimal]:
    """Never infer a discounted commitment from incomplete order evidence."""
    outcome, size = resting_terms(row)
    yes, no = resting_prices(row)
    limit = {"yes": yes, "no": no}.get(outcome)
    return size, money_math().multiply(size, limit if limit is not None else Decimal(1))


def evidence_key(rows: object) -> bytes:
    """Compare typed exchange fields in memory without retaining raw rows."""
    data = json.dumps(rows, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("ascii")).digest()


def _remember(rows: dict[str, str], row: dict, field: str) -> None:
    """Freeze each row before another page can reuse the adapter's buffers."""
    if not isinstance(row, dict) or not successful_read(row):
        raise ValueError("Invalid portfolio record")
    require_primary(row)
    key = identifier(row.get(field))
    if field == "event_ticker":
        key = key.upper()
    if key in rows:
        raise ValueError("Repeated portfolio record")
    rows[key] = evidence_key(row).hex()


async def review_positions(
    client, ticker: str, *, max_pages: int = MAX_PAGES, spellings: dict[str, str] | None = None
) -> tuple[dict | None, bytes]:
    """Return one holding and an in-memory comparison of all supplied positions.

    Unfiltered pages can cover multiple markets per event. Never infer a
    market's parent from its name. Legacy readers may omit event summaries.
    https://docs.kalshi.com/api-reference/portfolio/get-positions
    """
    if spellings is None:
        spellings = {}
    markets: dict[str, str] = {}
    events: dict[str, str] = {}
    coverage: set[bool] = set()
    selected = None

    async def read(**params):
        page = await client.get_positions(**params)
        if not isinstance(page, dict):
            raise ValueError("Missing positions")
        coverage.add("event_positions" in page)
        totals = page.get("event_positions", [])
        if len(coverage) != 1 or not isinstance(totals, list):
            raise ValueError("Inconsistent event coverage")
        for event in totals:
            _remember(events, event, "event_ticker")
            if "event_exposure_dollars" in event:
                cost = fixed_amount(event["event_exposure_dollars"])
                require_whole_alias(event, "event_exposure", cost, 100)
        return page

    stream = iter_pages(read, "market_positions", ticker=None, page_size=None, max_pages=max_pages)
    async with aclosing(stream):
        async for page in stream:
            for row in page:
                _remember(markets, row, "ticker")
                market = check_market_spelling(spellings, row["ticker"])
                if "position_fp" not in row:
                    raise ValueError("Missing fixed-point position")
                holding_cost(row, market)
                if matches_market(row, ticker):
                    selected = deepcopy(row)
    return selected, evidence_key([markets, events if True in coverage else None])


async def review_resting(
    client, ticker: str, *, max_pages: int = MAX_PAGES, spellings: dict[str, str] | None = None
) -> tuple[list[dict], bytes]:
    """Return the selected orders while comparing every visible working order."""
    if spellings is None:
        spellings = {}
    seen, requests, selected = {}, set(), []
    stream = iter_pages(
        client.get_orders,
        "orders",
        status="resting",
        ticker=None,
        page_size=None,
        max_pages=max_pages,
    )
    async with aclosing(stream):
        async for page in stream:
            for row in page:
                _remember(seen, row, "order_id")
                check_market_spelling(spellings, row.get("ticker"))
                if row.get("client_order_id") not in (None, ""):
                    request = identifier(row["client_order_id"])
                    if request in requests:
                        raise ValueError("Repeated resting request")
                    requests.add(request)
                resting_cost(row)
                direction(row)
                if matches_market(row, ticker):
                    selected.append(deepcopy(row))
    return selected, evidence_key(seen)


def funding_key(balance: dict) -> bytes:
    """Keep sub-cent changes visible without comparing volatile read timestamps."""
    terms = ("balance", "portfolio_value", "balance_dollars", "portfolio_value_dollars")
    return evidence_key({name: balance[name] for name in terms if name in balance})


@dataclass(frozen=True, repr=False)
class SaleReview:
    ticker: str
    side: str
    available: Decimal
    position_key: bytes
    orders_key: bytes


async def available_to_sell(
    client, ticker: str, side: str, *, with_evidence: bool = False
) -> Decimal | SaleReview:
    """Held contracts less every open order that could consume the same side.

    A buy on the opposite leg and a sale of the held leg are equivalent.
    This snapshot cannot determine who owns the position or reserve a lot.
    """
    against = {"yes": "no", "no": "yes"}[side.lower()]
    if with_evidence:
        spellings: dict[str, str] = {}
        position, position_key = await review_positions(client, ticker, spellings=spellings)
        signed = position_size(position, ticker) if position is not None else Decimal(0)
        held = max(signed if side.lower() == "yes" else signed.copy_negate(), Decimal(0))
    else:
        held = await client._held_on_side(ticker, side)
    if type(held) not in (int, float, Decimal):
        raise ValueError("Unverified holding")
    net = fixed_count(str(held))
    if with_evidence:
        rows, orders_key = await review_resting(client, ticker, spellings=spellings)
    else:
        rows = await fetch_all_pages(
            client.get_orders, "orders", page_size=None, ticker=ticker, status="resting"
        )
    seen = set()
    context = money_math()
    for row in rows:
        if not matches_market(row, ticker):
            continue
        oid = identifier(row.get("order_id"))
        if oid in seen:
            raise ValueError("Repeated resting order")
        seen.add(oid)
        size, _ = resting_cost(row)
        if direction(row) == against:
            net = context.subtract(net, size)
    if with_evidence:
        return SaleReview(ticker, side.lower(), net, position_key, orders_key)
    return net
