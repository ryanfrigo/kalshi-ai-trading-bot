"""Private, partial account views. Retain verified rows and flag any missing evidence."""

from contextlib import aclosing
from decimal import Decimal

from kalshi_toolbox.utils.balances import fixed_amount
from kalshi_toolbox.utils.exposure import (
    holding_cost,
    matches_market,
    resting_prices,
    resting_terms,
)
from kalshi_toolbox.utils.order_evidence import order_path_id, position_size
from kalshi_toolbox.utils.pagination import PageLimitReached, iter_pages
from kalshi_toolbox.utils.position_book import check_event_coverage, checked_ticker, unique_ticker


def _number(amount: Decimal) -> float:
    """Keep the display API numeric without silently rounding an exchange value."""
    value = float(amount)
    if Decimal(str(value)) != amount:
        raise ValueError("Amount cannot be displayed exactly")
    return value


def _position(row: dict, ticker: str, errors: list[str]) -> dict | None:
    try:
        size = position_size(row, ticker)
        absolute = size.copy_abs()
        count = int(absolute) if absolute == int(absolute) else _number(absolute)
    except ValueError:
        errors.append(f"position {ticker}")
        return None

    try:
        # A missing basis may be charged at face value for risk checks.
        # Only report an actual dollar value here, never the fallback estimate.
        _, cost = holding_cost(row, ticker)
        if size and "market_exposure_dollars" not in row:
            raise ValueError("Missing cost")
        exposure = _number(cost)
    except ValueError:
        exposure = None
        errors.append("position: unreadable dollar field")

    if not size:
        return None  # Historical turnover on a flat position is allowed.
    try:
        traded = _number(fixed_amount(row.get("total_traded_dollars")))
    except ValueError:
        traded = None
        errors.append("position: unreadable dollar field")
    return {
        "ticker": ticker,
        "side": "YES" if size > 0 else "NO",
        "count": count,
        "exposure": exposure,
        "traded": traded,
    }


async def read_positions(client, errors: list[str], *, marked: bool) -> list[dict]:
    """Read each page once. Older adapters may omit event totals throughout."""
    positions: list[dict] = []
    tickers: set[str] = set()
    events: set[str] = set()
    has_events = None
    absent = object()
    totals = absent

    async def position_page(**params):
        nonlocal totals
        response = await client.get_positions(**params)
        if not isinstance(response, dict):
            raise ValueError
        totals = response.get("event_positions", absent)
        if totals is not absent and not isinstance(totals, list):
            # This diagnostic can still show valid market rows on an incomplete
            # read. Keep the invalid totals for check_event_coverage below.
            response = response.copy()
            del response["event_positions"]
        if not isinstance(response.get("market_positions"), list):
            errors.append("positions: no list")
            return {**response, "market_positions": []}
        return response

    try:
        pages = iter_pages(position_page, "market_positions", max_pages=30)
        async with aclosing(pages):
            async for rows in pages:
                start = len(positions)
                for row in rows:
                    if not isinstance(row, dict):
                        errors.append("positions: bad row")
                        continue
                    try:
                        ticker = unique_ticker(row, "ticker", tickers)
                    except ValueError:
                        errors.append("positions: missing or duplicate ticker")
                        continue
                    position = _position(row, ticker, errors)
                    if position is not None:
                        positions.append(position)

                if has_events is None:
                    has_events = totals is not absent
                if has_events != (totals is not absent):
                    errors.append("positions: inconsistent event coverage")
                if totals is not absent:
                    try:
                        check_event_coverage(totals, len(positions) - start, events)
                    except ValueError:
                        errors.append("positions: inconsistent event coverage")
    except PageLimitReached:
        errors.append("positions: page cap")
    except Exception:
        errors.append("positions: incomplete read")

    if marked and not positions and not any(e.startswith("position") for e in errors):
        errors.append("positions: unexplained portfolio value")
    return positions


def _resting(row: object, ids: set[str], errors: list[str]) -> dict | None:
    if not isinstance(row, dict):
        errors.append("resting_orders: bad row")
        return None
    try:
        identity = order_path_id(row.get("order_id"))
        if identity in ids:
            raise ValueError("Repeated order ID")
    except ValueError:
        errors.append("resting_orders: missing or duplicate ID")
        return None
    ids.add(identity)
    try:
        ticker = checked_ticker(row.get("ticker"))
        matches_market(row, ticker)
    except ValueError:
        errors.append("resting_orders: unverified market or scope")
        return None

    remaining = row.get("remaining_count_fp")
    try:
        if remaining is None:
            raise ValueError("Missing remaining quantity")
        outcome, _ = resting_terms(row)
    except (TypeError, ValueError):
        errors.append("resting_orders: unverified terms")
        outcome = remaining = None

    price = None
    if remaining is not None:
        try:
            _, no = resting_prices(row)
            if no is not None:
                price = format(no, "f")
        except ValueError:
            errors.append("resting_orders: unverified price")

    return {
        "ticker": ticker,
        "outcome_side": outcome,
        "no_price": price,
        "remaining": remaining,
        "order_id": identity,
    }


async def read_resting(client, errors: list[str]) -> list[dict]:
    """Keep readable orders across pages even if a field on another order is malformed."""
    orders: list[dict] = []
    seen: set[str] = set()
    try:
        pages = iter_pages(client.get_orders, "orders", status="resting")
        async with aclosing(pages):
            async for rows in pages:
                for row in rows:
                    value = _resting(row, seen, errors)
                    if value is not None:
                        orders.append(value)
    except Exception:
        errors.append("resting_orders")
    return orders
