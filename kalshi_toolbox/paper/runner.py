#!/usr/bin/env python3
"""Review a private paper ledger or scan one named market with explicit inputs.

Run python -m kalshi_toolbox.paper.runner --help for actions and costs.
"""

import argparse
import asyncio
import sys
import time

from kalshi_toolbox.paper import tracker
from kalshi_toolbox.paper.dashboard import dashboard_path, generate_example, generate_html
from kalshi_toolbox.paper.public import PublicMarkets, check_ticker, read_book
from kalshi_toolbox.paper.review import PaperReportError, dollars, read_report
from kalshi_toolbox.paper.signals import ScanError, analyze, read_decision
from kalshi_toolbox.utils.execution_time import execution_time
from kalshi_toolbox.utils.logging_setup import get_trading_logger
from kalshi_toolbox.utils.market_quote import market_row
from kalshi_toolbox.utils.settlement import final_settlement

logger = get_trading_logger("paper_trader")


async def scan_and_log(ticker: str, *, decision: str | None = None, allow_provider: bool = False) -> int:
    """One fresh paper signal at most, conditional on two supported asks."""
    if type(allow_provider) is not bool or (decision is not None) == allow_provider:
        raise ScanError("Choose a local decision or explicitly opt in to provider requests.")
    try:
        check_ticker(ticker)
        local = read_decision(decision, ticker) if decision is not None else None
        if tracker.has_signal(ticker):
            return 0
        source = tracker.ledger_identity()
        client = PublicMarkets()
        try:
            started = time.monotonic()
            raw, first = read_book(await client.get_market(ticker), ticker, started)
            if tracker.ledger_identity() != source:
                raise ScanError("The paper ledger changed during the market read.")
            if not first.has_unit("YES") and not first.has_unit("NO"):
                return 0
            draft = await analyze(raw, first, local, logger, allow_provider=allow_provider)
            if draft is None:
                return 0
            # The confirmation has its own age budget, including the read,
            # closing the client and any contention for the SQLite writer.
            started = time.monotonic()
            _, latest = read_book(await client.get_market(ticker), ticker, started)
            if not latest.confirms(first):
                raise ScanError("Market terms or quote chronology changed while evaluating the signal.")
            if not latest.has_unit(draft.side) or latest.ask(draft.side) > first.ask(draft.side):
                return 0
        finally:
            await client.close()
        signal = tracker.log_signal(
            market_id=ticker, market_title=first.question, side=draft.side,
            entry_price=draft.entry_price, confidence=draft.confidence, reasoning=draft.rationale or "",
            strategy="paper-provider" if allow_provider else "paper-input", once_per_market=True,
            current=lambda: tracker.ledger_identity() == source and latest.current(),
        )
        return int(signal is not None)
    except ScanError:
        raise
    except Exception:
        raise ScanError("The paper scan could not verify the input, quote, decision or storage.") from None


async def check_settlements(*, strict=False):
    """Check Kalshi for settled markets and update signal outcomes."""
    source, pending = tracker.pending_batch()
    if not pending:
        logger.info("No pending signals to settle.")
        return 0

    kalshi = PublicMarkets()
    settled_count = 0
    failed = False

    try:
        for sig in pending:
            try:
                tracker.check_pending(sig)
                opened = execution_time(sig["timestamp"])
                ticker = sig["market_id"]
                response = await kalshi.get_market(ticker)
                market = market_row(response, ticker)
                evidence = final_settlement(market, ticker, opened)
                if evidence is None:
                    if str(market.get("status", "")).lower() == "finalized":
                        failed = True
                    continue
                value = evidence.yes_value
                changed = tracker.settle_signal(
                    sig["id"], value,
                    void=value is None, settled_at=evidence.at, expected=(source, sig),
                )
                settled_count += int(changed)
            except Exception:
                failed = True
                logger.warning("A paper settlement could not be verified. Kept pending.")
    finally:
        await kalshi.close()

    if strict and failed:
        raise ScanError("Some settlements could not be verified and remain pending. Check the local dashboard.")
    logger.info("Paper settlement pass complete", settled=settled_count, checked=len(pending))
    return settled_count


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_stats():
    _, stats = read_report()
    print("\n📊 Paper Trading Stats")
    print("=" * 40)
    print(f"  Total signals:  {stats['total_signals']}")
    print(f"  Settled:        {stats['settled']}")
    print(f"  Pending:        {stats['pending']}")
    print(f"  Wins:           {stats['wins']}")
    print(f"  Losses:         {stats['losses']}")
    print(f"  Win rate (before fees):   {stats['win_rate']}%")
    print(f"  Total P&L (before fees):  {dollars(stats['total_pnl'])}")
    print(f"  Avg return (before fees): {dollars(stats['avg_return'], 4)}")
    print(f"  Best trade:     {dollars(stats['best_trade'])}")
    print(f"  Worst trade:    {dollars(stats['worst_trade'])}")
    print("  Gross paper P&L excludes Kalshi trading fees.")
    print(f"  Estimated fees for one contract per signal    {dollars(stats['estimated_fees'])}")
    print(f"  P&L after estimated general taker fees        {dollars(stats['estimated_net_pnl'])}")
    print()


def _dashboard():
    path = dashboard_path()
    generate_html(str(path))
    print(f"Private paper dashboard saved to {path}")


async def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Paper signals · one hypothetical unit per market",
                                     allow_abbrev=False)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--settle", action="store_true", help="Check pending tickers using public market reads")
    actions.add_argument("--example", metavar="FILE.html",
                         help="Write a fictional dashboard without opening a ledger or using the network")
    actions.add_argument("--dashboard", action="store_true", help="Refresh the private local HTML dashboard")
    actions.add_argument("--stats", action="store_true", help="Print local paper statistics")
    actions.add_argument("--scan", metavar="TICKER", help="Check one market with public reads")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--decision", metavar="FILE", help="Supply a local JSON decision without model requests")
    source.add_argument("--allow-provider", action="store_true",
                        help="Send market data to the configured AI provider. Requests and retries can cost money.")
    parser.add_argument("--loop", action="store_true", help="Repeat an explicit provider scan, with possible charges")
    parser.add_argument("--interval", type=int, help="Seconds between repeated scans (default 900)")
    args = parser.parse_args(argv)
    if (args.scan is not None) != (args.decision is not None or args.allow_provider):
        parser.error("--scan requires exactly one of --decision FILE or --allow-provider")
    if args.loop and not args.allow_provider:
        parser.error("--loop requires --scan TICKER and --allow-provider")
    if args.interval is not None and (not args.loop or args.interval < 1):
        parser.error("--interval requires --loop and a positive number of seconds")

    try:
        if args.example is not None:
            generate_example(args.example)
            print("Fictional paper example saved. No ledger or network required.")
        elif args.stats:
            print_stats()
        elif args.dashboard:
            _dashboard()
        elif args.settle:
            try:
                count = await check_settlements(strict=True)
                print(f"Paper signals settled this pass: {count}")
            finally:
                _dashboard()
        elif args.scan is not None:
            while True:
                count = await scan_and_log(args.scan, decision=args.decision, allow_provider=args.allow_provider)
                print(f"Hypothetical signals added: {count}")
                _dashboard()
                if not args.loop or tracker.has_signal(args.scan):
                    break
                await asyncio.sleep(args.interval or 900)
        else:
            parser.print_help()
    except (ScanError, PaperReportError) as err:
        print(err, file=sys.stderr)
        return 1
    except Exception:
        print("Unable to update the paper ledger or dashboard. Check private file permissions and contents.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # No general trading log or shared latest.log for this standalone CLI.
    import logging
    import structlog

    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))
    raise SystemExit(asyncio.run(main()))
