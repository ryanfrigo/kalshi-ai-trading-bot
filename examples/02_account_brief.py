"""Read-only: balance, positions, resting orders and the risk-governor verdict.

    python examples/02_account_brief.py

The same snapshot is available as `python cli.py brief` and as the MCP `brief` tool.
"""
import asyncio

from kalshi_toolbox import KalshiClient, account_brief


async def main() -> None:
    client = KalshiClient()
    try:
        brief = await account_brief(client)
    finally:
        await client.close()

    gov = brief.get("governor") or {}
    print(f"equity          ${brief['equity']:,.2f}")
    print(f"cash            ${brief['cash']:,.2f}")
    print(f"open positions  {len(brief['positions'])}")
    print(f"resting orders  {len(brief['resting_orders'])}")
    print(f"governor halted {gov.get('halted')}  (drawdown {gov.get('drawdown_pct')}%)")
    if brief.get("read_errors"):
        print(f"incomplete reads: {len(brief['read_errors'])} (totals above may be low)")


if __name__ == "__main__":
    asyncio.run(main())
