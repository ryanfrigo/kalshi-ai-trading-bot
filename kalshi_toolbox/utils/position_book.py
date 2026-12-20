"""Read a balance and a complete, unfiltered list of unsettled positions.

https://docs.kalshi.com/api-reference/portfolio/get-positions
"""

from dataclasses import dataclass
import re

from kalshi_toolbox.utils.account_scope import require_primary
from kalshi_toolbox.utils.balances import (
    balance_cents,
    fixed_amount,
    has_position_mark,
    require_whole_alias,
)
from kalshi_toolbox.utils.exposure import holding_cost
from kalshi_toolbox.utils.pagination import fetch_all_pages


@dataclass(frozen=True, repr=False)
class Portfolio:
    cash_cents: int
    mark_cents: int
    open_market_count: int
    events: tuple[dict, ...]


def checked_ticker(value: object) -> str:
    """Accept bounded market and event labels without control or markup characters."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError("Invalid ticker")
    return value


def unique_ticker(row: dict, field: str, seen: set[str]) -> str:
    if not isinstance(row, dict):
        raise ValueError("Invalid position")
    ticker = checked_ticker(row.get(field))
    key = ticker.upper()
    if key in seen:
        raise ValueError("Repeated position")
    seen.add(key)
    return ticker


def check_event_coverage(totals: object, open_here: int, events: set[str]) -> None:
    """Check the supplied event summaries against this page of unfiltered positions."""
    if not isinstance(totals, list):
        raise ValueError("Missing event positions")
    positive = 0
    for row in totals:
        unique_ticker(row, "event_ticker", events)
        require_primary(row)
        cost = fixed_amount(row.get("event_exposure_dollars"))
        require_whole_alias(row, "event_exposure", cost, 100)
        if cost:
            positive += 1
    if (open_here and not totals) or positive > open_here:
        raise ValueError("Unconfirmed event coverage")


async def read_portfolio(client, *, allow_cash_only: bool = False) -> Portfolio:
    """Check the inputs shared by status and the allocator in one cursor walk.

    Unfiltered pages are grouped by event. A market can have zero cost and
    still be open. Never infer the event from a market name or claim that
    these separate balance and positions reads establish ownership.
    """
    balance = await client.get_balance()
    cash, mark = balance_cents(balance)
    marked = has_position_mark(balance)
    markets, events = set(), set()
    held = 0

    async def read(**params):
        nonlocal held
        page = await client.get_positions(**params)
        if not isinstance(page, dict) or not isinstance(page.get("market_positions"), list):
            raise ValueError("Missing market positions")
        require_primary(page)
        rows = page["market_positions"]
        # Legacy cash-only adapters can omit the event list on one empty page.
        if (
            allow_cash_only
            and not marked
            and not rows
            and "event_positions" not in page
            and params.get("cursor") is None
            and page.get("cursor") == ""
        ):
            return {**page, "event_positions": []}
        totals = page.get("event_positions")

        open_here = 0
        for row in rows:
            ticker = unique_ticker(row, "ticker", markets)
            if "position_fp" not in row:
                raise ValueError("Missing position count")
            size, _ = holding_cost(row, ticker)
            if size:
                open_here += 1

        check_event_coverage(totals, open_here, events)
        held += open_here
        return {**page, "event_positions": [dict(row) for row in totals]}

    event_rows = await fetch_all_pages(read, "event_positions")
    if marked and not held:
        raise ValueError("Unconfirmed market coverage")
    return Portfolio(cash, mark, held, tuple(event_rows))
