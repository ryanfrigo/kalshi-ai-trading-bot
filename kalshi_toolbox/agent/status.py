"""Private portfolio summary for the status tool. Never infer ownership.

https://docs.kalshi.com/api-reference/portfolio/get-positions
"""

from decimal import Decimal
import re

from kalshi_toolbox.utils.balances import (
    balance_cents,
    fixed_amount,
    fixed_count,
    money_math,
    require_whole_alias,
)
from kalshi_toolbox.utils.order_evidence import position_size, require_primary
from kalshi_toolbox.utils.pagination import fetch_all_pages


def _number(amount: Decimal) -> float:
    """Preserve the tool's JSON number contract without rounding away a fee."""
    number = float(amount)
    if Decimal(str(number)) != amount:
        raise ValueError("Unrepresentable status amount")
    return number


def _dollars(row: dict, name: str) -> float:
    raw = row.get(name + "_dollars")
    if name == "realized_pnl" and isinstance(raw, str) and raw.startswith("-"):
        amount = fixed_amount(raw[1:]).copy_negate()
    else:
        amount = fixed_amount(raw)
    require_whole_alias(row, name, amount, 100)
    return _number(amount)


def _unique_ticker(row: dict, field: str, seen: set[str]) -> str:
    if not isinstance(row, dict):
        raise ValueError("Invalid position")
    ticker = row.get(field)
    if (
        not isinstance(ticker, str)
        or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", ticker)
        or ticker in seen
    ):
        raise ValueError("Invalid or repeated position")
    seen.add(ticker)
    return ticker


def _event(row: dict, seen: set[str]) -> dict:
    ticker = _unique_ticker(row, "event_ticker", seen)
    require_primary(row)
    shares = fixed_count(row.get("total_cost_shares_fp"))
    require_whole_alias(row, "total_cost_shares", shares, 1)
    return {
        "event": ticker,
        "exposure": _dollars(row, "event_exposure"),
        "cost": _dollars(row, "total_cost"),
        "realized_pnl": _dollars(row, "realized_pnl"),
        "fees": _dollars(row, "fees_paid"),
    }


async def portfolio_status(client) -> dict:
    """Count net markets separately from events with positive cost basis.

    Both lists come from the same cursor walk. The position mark belongs in
    equity once. Neither cost basis nor realized P&L is an additional asset.
    The separate balance and positions reads are not an atomic snapshot.
    """
    balance = await client.get_balance()
    cash, mark = balance_cents(balance)
    require_primary(balance)
    markets, events = set(), set()
    held = 0

    async def read(**params):
        nonlocal held
        page = await client.get_positions(**params)
        if not isinstance(page, dict) or not isinstance(page.get("market_positions"), list):
            raise ValueError("Missing market positions")
        require_primary(page)
        for row in page["market_positions"]:
            ticker = _unique_ticker(row, "ticker", markets)
            if position_size(row, ticker):
                held += 1
        return page

    active = []
    for row in await fetch_all_pages(read, "event_positions"):
        item = _event(row, events)
        if item["exposure"] > 0:
            active.append(item)
    if (held and not events) or (not held and (active or mark)):
        raise ValueError("Unconfirmed market coverage")

    return {
        "cash": _number(money_math().divide(cash, 100)),
        "portfolio": _number(money_math().divide(mark, 100)),
        "equity": _number(money_math().divide(cash + mark, 100)),
        "open_market_count": held,
        "realized_pnl_basis": "before_fees",
        "active_positions": active,
    }
