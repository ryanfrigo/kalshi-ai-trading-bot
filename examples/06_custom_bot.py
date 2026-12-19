"""A complete custom bot in one file: your rule, a loop, guarded orders.

    python examples/06_custom_bot.py TICKER=0.10 OTHER-TICKER=0.80 --once
    python examples/06_custom_bot.py TICKER=0.10 --interval 300
    python examples/06_custom_bot.py TICKER=0.10 --interval 300 --live

Each argument is a market and your probability that it resolves YES. Every
cycle the bot checks the risk governor, reads each live order book, asks
`decide` what to do, and sends the answer through `place_guarded_order`.
Orders are a dry run unless you pass `--live`.

To make this your own bot, replace `decide`. Everything else can stay.
"""
import argparse
import asyncio
from typing import Optional

from kalshi_toolbox import KalshiClient, account_brief, best_book, place_guarded_order, taker_fee

MIN_EDGE = 0.05      # dollars per contract, after the taker fee
COUNT = 5            # contracts per order; the guard caps it further
MAX_ORDERS = 3       # per cycle


def decide(ticker: str, book: dict, my_prob_yes: float) -> Optional[dict]:
    """Your strategy. Return an order, or None to pass.

    This one buys the side whose price is at least MIN_EDGE below your
    probability, net of the taker fee.
    """
    for side, p_win, ask in (("yes", my_prob_yes, book["yes_ask"]),
                             ("no", 1 - my_prob_yes, book["no_ask"])):
        if ask is None or not 0 < ask < 1:
            continue
        edge = p_win - ask - taker_fee(COUNT, ask) / COUNT
        if edge >= MIN_EDGE:
            return {"side": side, "price": ask, "est_prob": p_win,
                    "rationale": f"custom bot: net edge {edge:+.3f}"}
    return None


async def cycle(client: KalshiClient, watchlist: dict, live: bool) -> None:
    brief = await account_brief(client)
    governor = brief["governor"]
    if brief.get("read_errors") or type(live) is not bool:
        print("Account or mode could not be verified. No orders this cycle.")
        return
    print(f"equity ${brief['equity']:.2f}  cash ${brief['cash']:.2f}  halted={governor['halted']}")
    if governor["halted"]:
        print("  governor halted: no new orders this cycle")
        return

    busy = {p["ticker"] for p in brief["positions"]} | {o["ticker"] for o in brief["resting_orders"]}
    sent = 0
    for ticker, prob in watchlist.items():
        if sent >= MAX_ORDERS:
            break
        if ticker in busy:
            print(f"  {ticker}: already held or resting, skip")
            continue
        book = best_book(await client.get_orderbook(ticker, depth=10), ticker=ticker)
        order = decide(ticker, book, prob)
        if order is None:
            print(f"  {ticker}: pass (YES ask {book['yes_ask']}, NO ask {book['no_ask']})")
            continue
        result = await place_guarded_order(client, ticker=ticker, count=COUNT, dry=not live, **order)
        sent += 1
        if result.get("reason") == "outcome_unknown" or (live and result.get("ok")
                                                        and not result.get("journaled")):
            raise SystemExit("Reconcile the request with the exchange before restarting.")
        outcome = "ok" if result.get("ok") else f"refused: {result.get('reason')}"
        print(f"  {ticker}: {order['side'].upper()} {result.get('count', 0)} at {order['price']:.4f} "
              f"({'LIVE' if live else 'dry run'}) -> {outcome}")


def parse_watchlist(items: list) -> dict:
    watchlist = {}
    for item in items:
        ticker, _, prob = item.partition("=")
        p = float(prob)
        if not ticker or not 0 < p < 1:
            raise SystemExit(f"bad argument {item!r}: use TICKER=PROBABILITY, 0 < probability < 1")
        watchlist[ticker.upper()] = p
    return watchlist


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("markets", nargs="+", metavar="TICKER=PROB", help="market and your P(YES)")
    ap.add_argument("--interval", type=int, default=300, help="seconds between cycles")
    ap.add_argument("--once", action="store_true", help="run one cycle and exit")
    ap.add_argument("--live", action="store_true", help="send real orders (default: dry run)")
    args = ap.parse_args()
    watchlist = parse_watchlist(args.markets)

    client = KalshiClient()
    try:
        while True:
            await cycle(client, watchlist, args.live)
            if args.once:
                break
            await asyncio.sleep(args.interval)
    finally:
        await client.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
