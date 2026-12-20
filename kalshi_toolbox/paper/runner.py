#!/usr/bin/env python3
"""
Paper trader: signal-only mode for the example LLM strategy.

Uses the same market scanning and AI analysis as the live bot, but instead of
placing real orders it logs every signal to SQLite.  A companion HTML dashboard
shows cumulative P&L, win rate, and individual signals.

Usage:
    python -m kalshi_toolbox.paper.runner                # Scan once, log signals, write the HTML page
    python -m kalshi_toolbox.paper.runner --settle       # Check settled markets and update outcomes
    python -m kalshi_toolbox.paper.runner --dashboard    # Regenerate the HTML page only
    python -m kalshi_toolbox.paper.runner --loop         # Continuous scanning (Ctrl-C to stop)
    python -m kalshi_toolbox.paper.runner --stats        # Print stats to terminal
"""

import asyncio
import argparse
import os

from kalshi_toolbox.paper.tracker import (
    log_signal,
    settle_signal,
    get_pending_signals,
    get_stats,
)
from kalshi_toolbox.paper.dashboard import generate_html
from kalshi_toolbox.utils.logging_setup import setup_logging, get_trading_logger
from kalshi_toolbox.utils.market_evidence import market_for_ticker, settlement_price

logger = get_trading_logger("paper_trader")

DASHBOARD_OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "paper_dashboard.html")


# ---------------------------------------------------------------------------
# Scanning: reuse the existing ingestion + decision pipeline
# ---------------------------------------------------------------------------

def _check_scope(ticker, max_markets):
    from kalshi_toolbox.paper.study import validate_ticker

    if ticker is not None:
        validate_ticker(ticker)
    if max_markets is not None and (type(max_markets) is not int or max_markets < 1):
        raise ValueError("Expected a positive decision limit")


async def scan_and_log(*, ticker: str | None = None, max_markets: int | None = None):
    """Record one hypothetical unit per eligible decision, never a proposal as a fill."""
    from contextlib import AsyncExitStack
    from dataclasses import replace
    from types import SimpleNamespace

    from kalshi_toolbox.clients.kalshi_client import KalshiClient
    from kalshi_toolbox.clients.xai_client import XAIClient
    from kalshi_toolbox.jobs.decide import make_decision_for_market
    from kalshi_toolbox.jobs.ingest import run_ingestion
    from kalshi_toolbox.utils.database import DatabaseManager, Market, entry_candidate
    from kalshi_toolbox.utils.entry_receipts import entry_ask

    _check_scope(ticker, max_markets)
    db = DatabaseManager()
    await db.initialize()
    queue = asyncio.Queue()
    if ticker is None:
        await run_ingestion(db, queue)
    else:
        await run_ingestion(db, queue, market_ticker=ticker)
    if queue.empty():
        logger.info("No markets were queued for paper review.")
        return 0

    seen = {row["market_id"] for row in get_pending_signals()}
    logged = candidates = skipped = errors = attempted = 0
    async with AsyncExitStack() as stack:
        kalshi = KalshiClient()
        stack.push_async_callback(kalshi.close)
        reads = SimpleNamespace(get_market=kalshi.get_market, get_balance=kalshi.get_balance,
                                get_positions=kalshi.get_positions)
        model = XAIClient(db_manager=db)
        stack.push_async_callback(model.close)

        while not queue.empty() and (max_markets is None or attempted < max_markets):
            market = queue.get_nowait()
            try:
                if (not isinstance(market, Market) or market.status != "active"
                        or (ticker is not None and market.market_id != ticker)
                        or market.has_position or market.market_id in seen):
                    skipped += 1
                    continue
                original = replace(market)
                seen.add(original.market_id)
                attempted += 1
                decision = await make_decision_for_market(
                    market=market, db_manager=db, xai_client=model, kalshi_client=reads,
                )
                if decision is None:
                    skipped += 1
                    continue
                if (market != original or not entry_candidate(decision, reserved=False)
                        or decision.market_id != original.market_id
                        or type(decision.confidence) not in (int, float)
                        or not 0.55 <= decision.confidence <= 1):
                    skipped += 1
                    continue
                candidates += 1
                proposal = replace(decision)
                # Ingestion stores a midpoint. Price a hypothetical single contract
                # only from a new quote observed after the decision was available.
                reply = await reads.get_market(original.market_id)
                market_for_ticker(reply, original.market_id)
                price = entry_ask(
                    reply, ticker=original.market_id, side=proposal.side.lower(), count=1,
                ) / 100
                if price > proposal.entry_price or proposal != decision:
                    skipped += 1
                    continue
                signal_id = log_signal(
                    market_id=original.market_id, market_title=original.title,
                    side=proposal.side, entry_price=price, confidence=proposal.confidence,
                    reasoning=proposal.rationale or "", strategy=proposal.strategy or "directional",
                    skip_pending=True,
                )
                if signal_id is not None:
                    logged += 1
                else:
                    skipped += 1
            except Exception:
                errors += 1
                logger.warning("Paper candidate could not be verified.")
            finally:
                queue.task_done()

    logger.info("Paper scan complete", attempted=attempted, candidates=candidates, logged=logged,
                skipped=skipped, unverified=errors)
    return logged


# ---------------------------------------------------------------------------
# Settlement: check outcomes for pending signals
# ---------------------------------------------------------------------------

async def check_settlements():
    """Check Kalshi for settled markets and update signal outcomes."""
    from kalshi_toolbox.clients.kalshi_client import KalshiClient

    pending = get_pending_signals()
    if not pending:
        logger.info("No pending signals to settle.")
        return 0

    kalshi = KalshiClient()
    settled_count = 0

    try:
        for sig in pending:
            try:
                ticker = sig["market_id"]
                market = market_for_ticker(await kalshi.get_market(ticker), ticker)
                status = market["status"].strip().lower()
                result = market.get("result")
                if status != "finalized" or not isinstance(result, str):
                    continue
                result = result.strip().lower()
                amount = market.get("settlement_value_dollars")
                void = result == "void"
                price = settlement_price("YES", result, amount, status)
                if (void and amount is not None) or (not void and price is None):
                    continue
                if settle_signal(sig["id"], price, void=void):
                    settled_count += 1
            except Exception:
                logger.warning("A signal could not be verified. Check the pending ledger.")
    finally:
        await kalshi.close()

    logger.info(f"Settled {settled_count}/{len(pending)} pending signals")
    return settled_count


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_stats():
    stats = get_stats()
    print("\n📊 Paper Trading Stats")
    print("=" * 40)
    print(f"  Total signals:  {stats['total_signals']}")
    print(f"  Settled:        {stats['settled']}")
    print(f"  Pending:        {stats['pending']}")
    print(f"  Wins:           {stats['wins']}")
    print(f"  Losses:         {stats['losses']}")
    print(f"  Win rate (before fees):   {stats['win_rate']}%")
    print(f"  Total P&L (before fees):  ${stats['total_pnl']:.2f}")
    print(f"  Avg return (before fees): ${stats['avg_return']:.4f}")
    print(f"  Best trade:     ${stats['best_trade']:.2f}")
    print(f"  Worst trade:    ${stats['worst_trade']:.2f}")
    print("  Note: paper P&L excludes Kalshi trading fees.")
    print()


async def main():
    parser = argparse.ArgumentParser(
        description="Paper signal logger. Scanning reads account state and can incur model charges.",
        allow_abbrev=False,
    )
    parser.add_argument("--ticker", help="consider one ticker when scanning")
    parser.add_argument("--max-markets", type=int, help="limit decision attempts per scan")
    parser.add_argument("--settle", action="store_true", help="Check settled markets")
    parser.add_argument("--dashboard", action="store_true", help="Regenerate HTML dashboard only")
    parser.add_argument("--stats", action="store_true", help="Print stats to terminal")
    parser.add_argument("--loop", action="store_true", help="Continuous scanning")
    parser.add_argument("--interval", type=int, default=900, help="Loop interval in seconds (default 15min)")
    args = parser.parse_args()
    try:
        _check_scope(args.ticker, args.max_markets)
    except ValueError as exc:
        parser.error(str(exc))
    if args.loop and args.interval < 1:
        parser.error("Loop interval must be positive")

    setup_logging()

    if args.stats:
        print_stats()
        return

    if args.dashboard:
        generate_html(DASHBOARD_OUT)
        print(f"✅ Dashboard generated: {DASHBOARD_OUT}")
        return

    if args.settle:
        await check_settlements()
        generate_html(DASHBOARD_OUT)
        print(f"✅ Dashboard updated: {DASHBOARD_OUT}")
        return

    # Default: scan once (or loop)
    while True:
        await scan_and_log(ticker=args.ticker, max_markets=args.max_markets)
        await check_settlements()
        generate_html(DASHBOARD_OUT)
        logger.info(f"📊 Dashboard updated: {DASHBOARD_OUT}")

        if not args.loop:
            break

        logger.info(f"💤 Sleeping {args.interval}s until next scan…")
        await asyncio.sleep(args.interval)


if __name__ == "__main__":
    asyncio.run(main())
