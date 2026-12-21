"""Check account readings before using them. Read-only and private.

    python3 -SB -m examples.02_account_brief --demo    # fictional, offline
    python -m examples.02_account_brief                # authenticated reads

CLI and MCP brief use the same reader. They can update a local risk baseline.
"""
import argparse
import asyncio


class DemoAccount:
    """The first resting order page is identical in both scenarios."""

    def __init__(self, missing_page):
        self.missing_page = missing_page

    async def get_balance(self):
        return {"balance": 950, "portfolio_value": 50}

    async def get_positions(self, **kwargs):
        return {"market_positions": [{"ticker": "DEMO-A", "position_fp": "-0.01"}], "cursor": ""}

    async def get_orders(self, *, status, limit, cursor):
        if cursor and self.missing_page:
            raise ConnectionError("missing page")
        return {
            "orders": [{
                "ticker": "DEMO-A" if cursor else "DEMO-B",
                "order_id": "second" if cursor else "first",
                "status": "resting", "book_side": "bid",
                "yes_price_dollars": "0.5000", "remaining_count_fp": "1.00",
            }],
            "cursor": "" if cursor else "next",
        }


class DemoGovernor:
    async def check(self, current_equity_cents):
        from kalshi_toolbox.risk.risk_governor import evaluate_risk

        return evaluate_risk(current_equity_cents, 1000, 1000, 10, 15)


def show(brief):
    gov = brief["governor"]
    errors = brief["read_errors"]
    for key in ("equity", "cash"):
        amount = brief[key]
        value = "unavailable" if amount is None else f"${amount:,.2f}"
        print(f"{key:<16}{value}")
    for name, field, prefix in (("open positions", "positions", "position"),
                                ("resting orders", "resting_orders", "resting_orders")):
        label = "incomplete" if any(e.startswith(prefix) for e in errors) else str(len(brief[field]))
        print(f"{name:<16}{label}")
    dd = gov.get("drawdown_pct")
    print("drawdown       ", "unavailable" if dd is None else f"{dd:.2f}%")
    print("governor       ", "halted" if gov["halted"] else "clear")
    if errors:
        print("Stop. Repeat the incomplete reads before relying on these figures.")


async def demo():
    from kalshi_toolbox.agent.brief import account_brief

    print("Fictional account · no keys or saved records")
    for missing in (True, False):
        print("\nSecond order page " + ("missing" if missing else "available"))
        brief = await account_brief(DemoAccount(missing), governor=DemoGovernor())
        show(brief)
        if not brief["read_errors"]:
            holding = brief["positions"][0]
            ticker = holding["ticker"]
            overlap = sum(order["ticker"] == ticker for order in brief["resting_orders"])
            print(f"{ticker} has {holding['count']} {holding['side']} and {overlap} resting order.")
    print("A shared ticker cannot establish ownership. Review order and fill IDs separately.")


async def main():
    from kalshi_toolbox import KalshiClient, account_brief

    client = KalshiClient()
    try:
        show(await account_brief(client))
    finally:
        await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Use only the fictional account")
    args = parser.parse_args()
    asyncio.run(demo() if args.demo else main())
