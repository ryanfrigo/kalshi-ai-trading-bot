"""Read-only: list open events, then print the live book for one market.

    python examples/01_read_markets.py                 # first liquid market found
    python examples/01_read_markets.py KXSOMETICKER    # a ticker you choose

Needs KALSHI_API_KEY and your private key (see env.template). Places no orders.
"""
import asyncio
import sys

from kalshi_toolbox import KalshiClient, best_book


async def main() -> None:
    client = KalshiClient()
    try:
        ticker = sys.argv[1] if len(sys.argv) > 1 else None
        if ticker is None:
            page = await client.get_events(status="open", limit=50, with_nested_markets=True)
            events = page.get("events", [])
            print(f"{len(events)} open events on the first page")
            markets = [m for e in events for m in e.get("markets", [])]
            markets.sort(key=lambda m: float(m.get("volume_24h_fp") or 0), reverse=True)
            if not markets:
                print("no markets returned")
                return
            ticker = markets[0]["ticker"]

        market = (await client.get_market(ticker))["market"]
        book = best_book(await client.get_orderbook(ticker, depth=10), ticker=ticker)
        print(f"{ticker}: {market.get('title', '')}")
        print(f"  status      {market.get('status')}")
        print(f"  closes      {market.get('close_time')}")
        print(f"  YES bid/ask {book['yes_bid']} / {book['yes_ask']}")
        print(f"  NO  bid/ask {book['no_bid']} / {book['no_ask']}")
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
