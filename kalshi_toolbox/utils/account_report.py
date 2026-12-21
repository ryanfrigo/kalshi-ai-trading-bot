"""Shared CLI and MCP account display. All exchange calls are reads.

Keep presentation separate from risk checks. Currency in a position may include
fractions of a cent, while the governor uses the whole cents in the balance.
"""
from decimal import Decimal, localcontext
import re

from kalshi_toolbox.utils.account_pages import (
    account_ticker, clean_response, fetch_all_pages, position_row_units,
)
from kalshi_toolbox.utils.funding import Funding, funding_from_balance


def dollars(value, *, signed=False) -> Decimal:
    """Nonnegative by default. Up to six places for quantity × price."""
    if type(value) not in (str, int, float, Decimal):
        raise ValueError("Invalid dollar amount")
    text = format(Decimal(str(value)), "f") if type(value) is float else str(value)
    digits = text.removeprefix("-") if signed else text
    if not re.fullmatch(r"(?:[0-9]{1,13}(?:\.[0-9]{1,6})?|\.[0-9]{1,6})", digits):
        raise ValueError("Invalid dollar amount")
    return Decimal(text)


def json_number(amount: Decimal) -> float:
    """Preserve the existing numeric JSON fields, including their last decimal."""
    result = float(amount)
    if Decimal(str(result)) != amount:
        raise ValueError("Dollar total exceeds supported precision")
    return result


def optional_dollars(row: dict, key: str, *, signed=False) -> float | None:
    """An absent supplemental field is unknown. A malformed field spoils the read."""
    if key not in row:
        return None
    return json_number(dollars(row[key], signed=signed))


def balance_summary(reply: dict) -> tuple[Funding, dict]:
    """Give the governor and display the same validated balance observation."""
    funds = funding_from_balance(reply)
    with localcontext() as ctx:
        ctx.prec = 28
        cash = dollars(reply.get("balance_dollars", Decimal(funds.cash) / 100))
        value = dollars(reply.get("portfolio_value_dollars", Decimal(funds.equity - funds.cash) / 100))
        amounts = {"cash": json_number(cash), "portfolio": json_number(value),
                   "equity": json_number(cash + value)}
        return funds, amounts


def market_holdings(rows: list, errors: list[str]) -> list[dict]:
    """Keep only unambiguous, open rows. Never round fractional holdings away."""
    seen = set()
    positions = {}
    for row in rows:
        if not isinstance(row, dict):
            errors.append("positions: bad row")
            continue
        try:
            ticker = account_ticker(row)
        except ValueError:
            errors.append("positions: bad row")
            continue
        if ticker in seen:
            positions.pop(ticker, None)
            errors.append("positions: duplicate ticker")
            continue
        seen.add(ticker)
        try:
            if not clean_response(row):
                raise ValueError("Invalid row")
            units = position_row_units(row)
            if not units:
                continue
            positions[ticker] = {
                "ticker": ticker,
                "side": "YES" if units > 0 else "NO",
                "count": abs(units) // 100 if units % 100 == 0 else abs(units) / 100,
                "exposure": optional_dollars(row, "market_exposure_dollars"),
                "traded": optional_dollars(row, "total_traded_dollars"),
                "realized_pnl": optional_dollars(row, "realized_pnl_dollars", signed=True),
            }
        except ValueError:
            errors.append(f"position {ticker}")
    return list(positions.values())


async def account_status(client) -> dict:
    """Fetch all pages and validate every event before showing a subtotal."""
    _, totals = balance_summary(await client.get_balance())
    active = []
    seen = set()
    for row in await fetch_all_pages(client.get_positions, "event_positions"):
        event = account_ticker(row, "event_ticker")
        if event in seen:
            raise ValueError("Repeated event position")
        seen.add(event)
        exposure = dollars(row.get("event_exposure_dollars"))
        if exposure:
            active.append({
                "event": event,
                "exposure": json_number(exposure),
                "cost": optional_dollars(row, "total_cost_dollars"),
                "realized_pnl": optional_dollars(row, "realized_pnl_dollars", signed=True),
                "fees": optional_dollars(row, "fees_paid_dollars", signed=True),
            })
    return {**totals, "active_positions": active}


def _cell(amount, width=10) -> str:
    if amount is None:
        return "unavailable"
    # At least two places, preserving any smaller nonzero amounts.
    whole, _, fraction = format(Decimal(str(amount)), ",f").partition(".")
    value = whole + "." + fraction.rstrip("0").ljust(2, "0")
    return f"${value:>{width}}"


def _total(rows: list, key: str) -> str:
    with localcontext() as ctx:
        ctx.prec = 28
        if any(row[key] is None for row in rows):
            return "unavailable"
        return _cell(sum(Decimal(str(row[key])) for row in rows))


def status_lines(status: dict) -> list[str]:
    active = status["active_positions"]
    lines = [
        "=" * 56, "  PORTFOLIO STATUS", "=" * 56,
        f"  Available Cash:     {_cell(status['cash'])}",
        f"  Position Value:     {_cell(status['portfolio'])}",
        f"  Total Portfolio:    {_cell(status['equity'])}",
        f"  Active Positions:   {len(active):>10}",
    ]
    if active:
        lines += [
            "", "  Active events only. Totals exclude events with zero exposure.",
            f"  {'Event':<30} {'Exposure':>11} {'Cost':>11} {'P&L':>11} {'Fees':>11}",
        ]
        for row in active:
            cells = " ".join(f"{_cell(row[key]):>11}" for key in ("exposure", "cost", "realized_pnl", "fees"))
            lines.append(f"  {row['event']:<30} {cells}")
        lines += [
            "", f"  Total Exposure:     {_total(active, 'exposure')}",
            f"  Total Realized P&L: {_total(active, 'realized_pnl')}",
            f"  Total Fees Paid:    {_total(active, 'fees')}",
        ]
    return [*lines, "=" * 56]
