"""Try a rule offline or preview it against a configured account.

    python3 -SB -m examples.06_custom_bot --demo 1
    python -m examples.06_custom_bot TICKER=0.10 OTHER-TICKER=0.80 --once
    python -m examples.06_custom_bot TICKER=0.10 --interval 300

A typed YES probability stays fixed between previews. Replace decide to
change the rule. The optional --live flag requires --once, one market and
no interval. Never use this example unattended or on a shared account.
For an offline comparison without credentials, see 08_compare_strategies.py.
"""

import argparse
import asyncio
from fractions import Fraction
import re

import kalshi_toolbox as toolbox
from kalshi_toolbox.paper.books import read_book
from kalshi_toolbox.proposals import parse_proposal
from kalshi_toolbox.utils.account_pages import clean_response
from kalshi_toolbox.utils.funding import estimate_entry_cents

MIN_EDGE_CENTS = 5
COUNT = 5
MAX_PREVIEWS = 3
TICKER = re.compile(r"[A-Z0-9][A-Z0-9._-]{0,99}")


def decide(ticker: str, book: dict, my_prob_yes: float) -> dict | None:
    """Return a proposal at the ask, or pass. Prices are dollars."""
    yes = Fraction(str(my_prob_yes))
    for side, win in (("yes", yes), ("no", 1 - yes)):
        ask = book[side + "_ask"]
        if ask is None:
            continue
        # The guard may cap the quantity. Check one whole contract.
        if win * 100 >= estimate_entry_cents(1, ask) + MIN_EDGE_CENTS:
            return {"side": side, "price": ask, "est_prob": float(win),
                    "rationale": "custom bot example"}
    return None


def proposal(market: dict) -> dict | None:
    """Provide identical inputs and caps to the replay and account preview."""
    ticker = market["ticker"]
    book = {k: market[k] for k in ("yes_ask", "no_ask", "yes_depth", "no_depth")}
    raw = decide(ticker, book, market["model_prob"])
    if raw is None:
        return None
    order = parse_proposal(raw, ticker)
    side, price = order["side"], order["price"]
    order["count"] = min(COUNT, order["count"] or COUNT, market[side + "_depth"])
    if not order["count"] or price != market[side + "_ask"]:
        return None
    if Fraction(str(order["est_prob"])) * 100 < estimate_entry_cents(1, price) + MIN_EDGE_CENTS:
        return None
    return order


def replay(sample: int):
    """Call the same decision function on fictional books before account checks."""
    from kalshi_toolbox.paper.strategy import Strategy
    from kalshi_toolbox.paper.study import evaluate, synthetic

    rule = Strategy(proposal, forecasts=True, cost=1, size=COUNT, limit=99)
    result = evaluate(*synthetic(sample), rule=rule).summary
    print(f"Fictional sample {sample} · {result['snapshots']} observations · "
          f"{result['trades']} simulated entries · {result['contracts']} contracts")
    print(f"Estimated fees {result['fees_cents']}¢ · forecast cost {result['forecast_cost_cents']}¢ "
          f"· net {result['net_cents']}¢")


def busy_tickers(brief: dict) -> set[str] | None:
    """Stop on a halt, a reported read error or unidentified inventory."""
    if not clean_response(brief) or brief.get("read_errors") != []:
        return None
    governor = brief.get("governor")
    if not clean_response(governor) or governor.get("halted") is not False:
        return None
    for field in ("cash", "equity"):
        value = brief.get(field)
        if type(value) not in (float, int) or not 0 < value < 2**53:
            return None
    busy = set()
    for field in ("positions", "resting_orders"):
        if not isinstance(brief.get(field), list):
            return None
        for row in brief[field]:
            ticker = row.get("ticker") if clean_response(row) else None
            if not isinstance(ticker, str) or not TICKER.fullmatch(ticker):
                return None
            busy.add(ticker)
    return busy


def _book(reply, ticker):
    if (not clean_response(reply) or reply.get("ticker", ticker) != ticker
            or not clean_response(reply.get("orderbook_fp"))):
        raise ValueError("Invalid book")
    top = read_book(reply)
    if top.yes_ticks % 100 or top.no_ticks % 100:
        raise ValueError("This example requires whole-cent asks")
    q = top.quote
    return {"yes_ask": q.yes_ask / 100, "no_ask": q.no_ask / 100,
            "yes_depth": q.yes_depth, "no_depth": q.no_depth}


def _message(result, live):
    state = result.get("order_state")
    if result.get("journal_error") or state == "review":
        return "Stop and reconcile the order and journal before continuing."
    if result.get("ok") is False:
        return f"Refused ({result.get('reason', 'unknown')})"
    if not live and result.get("dry") is True:
        return f"Preview {result['count']} at {result['price_cents']}¢"
    if state in ("filled", "unfilled", "partial") and "fill_count" in result:
        return f"Requested {result['count']} at {result['price_cents']}¢, filled {result['fill_count']}"
    return "Stop and reconcile the order and journal before continuing."


async def cycle(client: "toolbox.KalshiClient", watchlist: dict, live: bool) -> None:
    if type(live) is not bool or live and len(watchlist) != 1:
        raise ValueError("Live mode requires one market")
    for ticker, prob in watchlist.items():
        if (not isinstance(ticker, str) or not TICKER.fullmatch(ticker)
                or type(prob) is not float or not 0 < prob < 1):
            raise ValueError("Invalid watchlist")

    busy = busy_tickers(await toolbox.account_brief(client))
    if busy is None:
        print("Skipped cycle. Check the account reads, funding and governor.")
        return

    previews = 0
    for ticker, prob in watchlist.items():
        if previews >= MAX_PREVIEWS:
            break
        if ticker in busy:
            print(ticker, "already held or resting")
            continue
        try:
            book = _book(await client.get_orderbook(ticker, depth=10), ticker)
        except ValueError:
            print(ticker, "needs a valid two-sided book with whole-cent prices")
            continue
        order = proposal({**book, "ticker": ticker, "model_prob": prob})
        if order is None:
            print(ticker, "pass")
            continue

        # This client's "market" means immediate-or-cancel at the specified limit.
        result = await toolbox.place_guarded_order(
            client, ticker=ticker, side=order["side"], count=order["count"], price=order["price"],
            est_prob=order["est_prob"], rationale=order["rationale"], type_="market",
            require_flat=True, min_net_edge_cents=MIN_EDGE_CENTS, dry=not live,
        )
        print(ticker, order["side"].upper(), _message(result, live))
        previews += 1


def parse_watchlist(items: list) -> dict:
    watchlist = {}
    for item in items:
        raw, _, value = item.partition("=")
        ticker = raw.upper()
        if (not raw.isascii() or not TICKER.fullmatch(ticker) or ticker in watchlist
                or not re.fullmatch(r"0?\.[0-9]{1,12}", value) or not 0 < float(value) < 1):
            raise SystemExit("Use each market once with a decimal YES probability, e.g. TICKER=0.52")
        watchlist[ticker] = float(value)
    if not watchlist:
        raise SystemExit("Supply at least one market")
    return watchlist


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--demo", type=int, choices=range(1, 7), help="replay a fictional sample offline")
    ap.add_argument("markets", nargs="*", metavar="TICKER=PROB", help="market and your P(YES)")
    ap.add_argument("--interval", type=int, help="seconds between previews (default 300)")
    ap.add_argument("--once", action="store_true", help="run one cycle and exit")
    ap.add_argument("--live", action="store_true", help="allow one real attempt with --once and one market")
    args = ap.parse_args()
    if args.demo is not None:
        if args.markets or args.once or args.live or args.interval is not None:
            ap.error("--demo runs alone, without account options")
        replay(args.demo)
        return
    if args.interval is not None and args.interval < 1:
        ap.error("--interval must be positive")
    if args.live and (not args.once or len(args.markets) != 1 or args.interval is not None):
        ap.error("--live requires --once, one market and no --interval")
    watchlist = parse_watchlist(args.markets)

    client = toolbox.KalshiClient()
    try:
        while True:
            await cycle(client, watchlist, args.live)
            if args.once:
                break
            await asyncio.sleep(args.interval or 300)
    finally:
        await client.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
