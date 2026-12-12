"""Stream live ticker and trade messages for one or more markets.

    python examples/04_stream_ticker.py TICKER [TICKER ...] [--seconds 30]

Read-only.
"""
import argparse
import asyncio

from kalshi_toolbox import KalshiWebSocket
from kalshi_toolbox.clients.kalshi_ws import CHANNEL_TICKER, CHANNEL_TRADE


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--seconds", type=float, default=30.0)
    args = ap.parse_args()

    ws = KalshiWebSocket(publish_to_event_bus=False)

    @ws.on_ticker
    async def on_ticker(msg):
        m = msg.get("msg", msg)
        print("ticker", m.get("market_ticker"), "yes_bid", m.get("yes_bid_dollars"),
              "yes_ask", m.get("yes_ask_dollars"))

    @ws.on_trade
    async def on_trade(msg):
        m = msg.get("msg", msg)
        print("trade ", m.get("market_ticker"), "count", m.get("count_fp"),
              "yes_price", m.get("yes_price_dollars"))

    await ws.connect()
    await ws.subscribe(args.tickers, [CHANNEL_TICKER, CHANNEL_TRADE])
    runner = asyncio.create_task(ws.run())
    try:
        await asyncio.sleep(args.seconds)
    finally:
        await ws.close()
        runner.cancel()


if __name__ == "__main__":
    asyncio.run(main())
