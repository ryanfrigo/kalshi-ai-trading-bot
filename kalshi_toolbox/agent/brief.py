"""Read-only, best-effort account summaries. Incomplete reads can never clear a market."""
from kalshi_toolbox.risk.risk_governor import RiskGovernor
from kalshi_toolbox.utils.account_pages import (
    account_ticker, clean_response, iter_account_pages, remaining_units,
)
from kalshi_toolbox.utils.account_report import balance_summary, market_holdings
from kalshi_toolbox.utils.order_lookup import order_outcome, order_yes_price, valid_order_id


def _resting_orders(rows: list, errors: list[str]) -> list[dict]:
    seen = set()
    orders = {}
    for row in rows:
        oid = row.get("order_id") if isinstance(row, dict) else None
        if not valid_order_id(oid):
            errors.append("resting_orders: bad row")
            continue
        if oid in seen:
            orders.pop(oid, None)
            errors.append("resting_orders: duplicate ID")
            continue
        seen.add(oid)
        try:
            side = order_outcome(row)
            remaining = remaining_units(row)
            if not clean_response(row) or not side or not remaining:
                raise ValueError("Invalid resting order")
            orders[oid] = {
                "ticker": account_ticker(row), "order_id": oid, "outcome_side": side,
                "no_price": f"0.{10000 - order_yes_price(row):04d}",
                "remaining": f"{remaining // 100}.{remaining % 100:02d}",
            }
        except ValueError:
            errors.append("resting_orders: bad row")
    return list(orders.values())


async def account_brief(kalshi_client, governor=None) -> dict:
    """Use a single balance read. Always inspect read_errors before using the rows.

    The output includes private tickers and order identifiers. The account can
    change between pages. Even a complete read cannot prove who owns a position.
    """
    gov = governor or RiskGovernor(kalshi_client=kalshi_client)
    errors: list[str] = []
    amounts = {"cash": None, "portfolio": None, "equity": None}

    async def read_equity():
        try:
            funds, values = balance_summary(await kalshi_client.get_balance())
        except Exception:
            return 0
        amounts.update(values)
        return funds.equity

    if isinstance(gov, RiskGovernor):
        decision = await gov.check_equity_read(read_equity)
    else:
        # Library callers can supply a stateless evaluator.
        decision = await gov.check(current_equity_cents=await read_equity())
    verdict = decision.to_dict()
    if any(reason.startswith("STATE_CHANGED:") for reason in verdict.get("reasons", [])):
        amounts = dict.fromkeys(amounts)
    if amounts["equity"] is None:
        errors.append("balance")

    async def positions_page(**options):
        page = await kalshi_client.get_positions(**options)
        if clean_response(page) and not isinstance(page.get("market_positions"), list):
            # A valid cursor can still retrieve later pages for diagnostics.
            errors.append("positions: no list")
            return {**page, "market_positions": []}
        return page

    rows = []
    try:
        async for batch in iter_account_pages(positions_page, "market_positions"):
            rows.extend(batch)
    except Exception:
        errors.append("positions: incomplete")
    positions = market_holdings(rows, errors)

    orders = []
    try:
        async for batch in iter_account_pages(kalshi_client.get_orders, "orders", status="resting"):
            orders.extend(batch)
    except Exception:
        errors.append("resting_orders")
    resting = _resting_orders(orders, errors)
    return {**amounts, "governor": verdict, "positions": positions,
            "resting_orders": resting, "read_errors": errors}
