"""A minimal strategy skeleton: your probability vs the live book, on paper.

    python examples/05_paper_strategy.py TICKER --prob 0.10
    python examples/05_paper_strategy.py TICKER --prob 0.10 --min-edge 0.05 --count 10

You supply the probability that the market resolves YES (replace `my_probability`
with your own model). The script reads the live order book, subtracts the taker
fee, and logs a paper signal when either side clears the minimum edge.
No orders are placed: signals go to the local paper-trading database.
"""
import argparse
import asyncio

from kalshi_toolbox import KalshiClient, best_book, taker_fee
from kalshi_toolbox.paper.tracker import get_stats, log_signal


def my_probability(market: dict, cli_prob: float) -> float:
    """Return P(YES) for this market. Replace the body with your model."""
    return cli_prob


def net_edge(p_win: float, ask: float, count: int) -> float:
    """Expected profit per contract at `ask`, after the taker fee."""
    return p_win - ask - taker_fee(count, ask) / count


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ticker")
    ap.add_argument("--prob", type=float, required=True, help="your P(YES), 0 to 1")
    ap.add_argument("--min-edge", type=float, default=0.03, help="dollars per contract")
    ap.add_argument("--count", type=int, default=10)
    args = ap.parse_args()

    client = KalshiClient()
    try:
        market = (await client.get_market(args.ticker))["market"]
        book = best_book(await client.get_orderbook(args.ticker, depth=10), ticker=args.ticker)
    finally:
        await client.close()

    p_yes = my_probability(market, args.prob)
    print(f"{args.ticker}: P(YES)={p_yes:.2f}  YES ask={book['yes_ask']}  NO ask={book['no_ask']}")

    logged = False
    for side, p_win, ask in (("yes", p_yes, book["yes_ask"]), ("no", 1 - p_yes, book["no_ask"])):
        if ask is None or not 0 < ask < 1:
            print(f"  {side.upper()}: no ask on the book")
            continue
        edge = net_edge(p_win, ask, args.count)
        print(f"  {side.upper()}: net edge {edge:+.4f} per contract at {ask:.4f}")
        if edge >= args.min_edge:
            signal_id = log_signal(
                market_id=args.ticker,
                market_title=market.get("title", ""),
                side=side,
                entry_price=ask,
                confidence=p_win,
                reasoning=f"example strategy: net edge {edge:+.3f}",
                strategy="example",
            )
            print(f"  logged paper signal #{signal_id}")
            logged = True
    if not logged:
        print("  no side clears the minimum edge: no signal")
    print("paper stats:", get_stats())


if __name__ == "__main__":
    asyncio.run(main())
