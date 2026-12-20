"""Private portfolio summary for the status tool. Never infer ownership.

https://docs.kalshi.com/api-reference/portfolio/get-positions
"""

from decimal import Decimal

from kalshi_toolbox.utils.balances import (
    fixed_amount,
    fixed_count,
    money_math,
    require_whole_alias,
)
from kalshi_toolbox.utils.position_book import read_portfolio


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


def _event(row: dict) -> dict:
    shares = fixed_count(row.get("total_cost_shares_fp"))
    require_whole_alias(row, "total_cost_shares", shares, 1)
    return {
        "event": row["event_ticker"],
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
    book = await read_portfolio(client)
    cash, mark = book.cash_cents, book.mark_cents
    active = []
    for row in book.events:
        item = _event(row)
        if item["exposure"] > 0:
            active.append(item)
    return {
        "cash": _number(money_math().divide(cash, 100)),
        "portfolio": _number(money_math().divide(mark, 100)),
        "equity": _number(money_math().divide(cash + mark, 100)),
        "open_market_count": book.open_market_count,
        "realized_pnl_basis": "before_fees",
        "active_positions": active,
    }
