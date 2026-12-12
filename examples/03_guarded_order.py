"""Size and gate one limit order. Dry run unless you pass --live.

    python examples/03_guarded_order.py TICKER no 5 0.42          # dry run
    python examples/03_guarded_order.py TICKER no 5 0.42 --live   # real order

Arguments: ticker, side (yes/no), contract count, limit price in dollars.

The order goes through the guard stack in place_guarded_order: risk governor,
Edge Policy, market tradeable, price in range, position and cash caps. A live
order is also written to the decision journal (data/runtime/).
"""
import argparse
import asyncio
import json

from kalshi_toolbox import KalshiClient, place_guarded_order


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ticker")
    ap.add_argument("side", choices=["yes", "no"])
    ap.add_argument("count", type=int)
    ap.add_argument("price", type=float, help="limit price in dollars, 0.01 to 0.99")
    ap.add_argument("--est-prob", type=float, default=None,
                    help="your probability that this side wins (journaled for scoring)")
    ap.add_argument("--live", action="store_true", help="send the order (default: dry run)")
    args = ap.parse_args()

    client = KalshiClient()
    try:
        result = await place_guarded_order(
            client,
            ticker=args.ticker,
            side=args.side,
            count=args.count,
            price=args.price,
            est_prob=args.est_prob,
            rationale="examples/03_guarded_order.py",
            dry=not args.live,
        )
    finally:
        await client.close()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())
