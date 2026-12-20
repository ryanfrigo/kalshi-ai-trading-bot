#!/usr/bin/env python3
"""
Position Sync Tool

This script syncs your current Kalshi positions into the database
for a local inventory snapshot. It cannot reconstruct historical cost or P&L.

It reads every position and its market first, then replaces every local position
row in one transaction. A failed read changes nothing. Entry prices become today's
mid, and stops, strategy and exit-order ids on the old rows are lost. Closed-status
rows are deleted too, and markets.has_position stays 1 on markets that lost their row.

Stop the bot and back up the database first. A concurrent write can be lost.
A match verifies ticker, side and quantity only. Synced positions do not
establish which process or user opened them.
"""

import asyncio
import re
import sys
import os
from dataclasses import asdict
from datetime import datetime
from typing import List, Dict

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.strategies.safe_compounder import _fetch_all_pages
from kalshi_toolbox.utils.database import DatabaseManager, Position, TradeLog
from kalshi_toolbox.utils.logging_setup import get_trading_logger
from kalshi_toolbox.utils.market_prices import get_market_prices, held_side_mid, signed_position

logger = get_trading_logger(__name__)


async def _read_all_positions(kalshi_client) -> List[Dict]:
    """Every market_positions row, or raise. A null list can't be told from a bad reply,
    and this list decides which local rows survive."""
    rows: List[Dict] = []
    seen = set()

    async def page(**kw):
        resp = await kalshi_client.get_positions(**kw)
        if not isinstance(resp, dict) or not isinstance(resp.get('market_positions'), list):
            raise RuntimeError("positions reply has no market_positions list")
        # A destructive replacement needs an explicit end to pagination.
        # https://docs.kalshi.com/getting_started/pagination
        cursor = resp.get("cursor")
        if (not isinstance(cursor, str) or not cursor.isprintable()
                or any(c.isspace() for c in cursor) or "error" in resp or "errors" in resp):
            raise RuntimeError("incomplete positions response")
        for row in resp["market_positions"]:
            ticker = row.get("ticker") if isinstance(row, dict) else None
            if (not isinstance(ticker, str) or not ticker or not ticker.isprintable()
                    or any(c.isspace() for c in ticker) or ticker in seen):
                raise RuntimeError("invalid or repeated position ticker")
            # signed_position defaults an absent field to flat. Never let that
            # fallback or a rounded-to-zero malformed count decide a deletion.
            raw = row.get("position_fp")
            if not isinstance(raw, str) or not re.fullmatch(r"-?[0-9]{1,13}(?:\.[0-9]{1,2})?", raw):
                raise RuntimeError("unreadable fixed-point position count")
            seen.add(ticker)
            rows.append(row)
        return resp

    await _fetch_all_pages(page, 'market_positions')
    return rows


async def sync_positions_to_database():
    """Sync current Kalshi positions to database."""
    
    kalshi_client = KalshiClient()
    db_manager = DatabaseManager()
    
    try:
        await db_manager.initialize()
        
        print("🔄 Syncing positions from Kalshi to database...")
        
        # Get current Kalshi positions
        market_positions = await _read_all_positions(kalshi_client)

        print(f"📊 Found {len(market_positions)} positions on Kalshi")

        # Get current database positions
        db_positions = await db_manager.get_open_positions()
        print(f"💾 Found {len(db_positions)} open positions in database")

        # Build every new row before touching the table: any failure here deletes nothing
        new_positions = []

        for kalshi_pos in market_positions:
            ticker = kalshi_pos["ticker"]
            position_count = signed_position(kalshi_pos)
            if position_count == 0:
                continue

            # Get market data for pricing
            market_data = await kalshi_client.get_market(ticker)
            if not market_data or 'market' not in market_data:
                raise RuntimeError(f"no market data for {ticker}")
            market_info = market_data['market']
            if market_info.get('ticker', ticker) != ticker:
                raise RuntimeError('quote belongs to a different market')

            # Determine side and current price
            side = 'YES' if position_count > 0 else 'NO'
            current_price = held_side_mid(market_info, position_count)

            # The exit logic reads this as an entry price, so half a quote can't stand in
            yes_bid, yes_ask, no_bid, no_ask = get_market_prices(market_info)
            bid, ask = (yes_bid, yes_ask) if position_count > 0 else (no_bid, no_ask)
            if not (0 < bid <= ask <= 1 and 0 < current_price < 1):
                raise RuntimeError(f"no two-sided {side} quote for {ticker}: bid {bid}, ask {ask}")

            new_positions.append(Position(
                market_id=ticker,
                side=side,
                entry_price=current_price,  # Use current price as entry
                quantity=abs(position_count),
                timestamp=datetime.now(),
                rationale="Synced from Kalshi",
                confidence=0.5,  # Default confidence
                live=True,
                status='open',
                strategy='manual_sync'  # Mark as synced
            ))

        # One transaction: a failed insert rolls the delete back
        import aiosqlite
        async with aiosqlite.connect(db_manager.db_path) as db:
            await db.execute("BEGIN IMMEDIATE")
            # A fresh snapshot does not prove order history, cost basis or ownership.
            # Recheck inside the transaction so a concurrent claim cannot be lost.
            protected = await db.execute("""
                SELECT 1 FROM entry_receipts WHERE state IN ('pending', 'review')
                UNION ALL
                SELECT 1 FROM positions p WHERE status = 'pending' OR exit_order_id IS NOT NULL
                   OR (status = 'open' AND (live = 0 OR EXISTS (
                       SELECT 1 FROM entry_receipts r WHERE r.position_id = p.id
                   )))
                LIMIT 1
            """)
            if await protected.fetchone():
                print("Sync stopped. Reconcile protected entries or exits first. No rows replaced.")
                return False
            await db.execute("DELETE FROM positions")
            for position in new_positions:
                row = asdict(position)
                row['timestamp'] = position.timestamp.isoformat()
                await db.execute("""
                    INSERT OR REPLACE INTO positions (market_id, side, entry_price, quantity, timestamp, rationale, confidence, live, status, strategy, stop_loss_price, take_profit_price, max_hold_hours, target_confidence_change)
                    VALUES (:market_id, :side, :entry_price, :quantity, :timestamp, :rationale, :confidence, :live, :status, :strategy, :stop_loss_price, :take_profit_price, :max_hold_hours, :target_confidence_change)
                """, row)
                await db.execute("UPDATE markets SET has_position = 1 WHERE market_id = ?", (position.market_id,))
            await db.commit()

        active_positions = len(new_positions)

        print(f"\n✅ Sync complete!")
        print(f"📊 Active positions: {active_positions}")
        
        return True
        
    except Exception as exc:
        print(f"❌ Position sync failed ({type(exc).__name__}). Check the source and database.")
        return False
        
    finally:
        await kalshi_client.close()
        await db_manager.close()


async def close_database_position(db_manager: DatabaseManager, position: Position):
    """Close a database position and create a trade log."""
    
    # Create a trade log for the closed position
    trade_log = TradeLog(
        market_id=position.market_id,
        side=position.side,
        entry_price=position.entry_price,
        exit_price=position.entry_price,  # Use same price for zero P&L
        quantity=position.quantity,
        pnl=0.0,  # Zero P&L since we're just cleaning up
        entry_timestamp=position.timestamp,
        exit_timestamp=datetime.now(),
        rationale="Position sync cleanup",
        strategy=position.strategy or 'unknown'
    )
    
    # Add trade log and close position
    await db_manager.add_trade_log(trade_log)
    
    # Update position status to closed
    import aiosqlite
    async with aiosqlite.connect(db_manager.db_path) as db:
        await db.execute(
            "UPDATE positions SET status = 'closed' WHERE market_id = ? AND side = ?",
            (position.market_id, position.side)
        )
        await db.commit()


async def verify_sync() -> bool:
    """Compare actual holdings. Matching counts alone can hide a different market or side."""
    print("\n🔍 Verifying sync results...")
    kalshi_client = KalshiClient()
    db_manager = DatabaseManager()
    try:
        await db_manager.initialize()
        rows = await _read_all_positions(kalshi_client)
        expected = sorted(
            (row["ticker"], "YES" if count > 0 else "NO", abs(count))
            for row in rows if (count := signed_position(row)) != 0
        )
        positions = await db_manager.get_open_positions()
        actual = sorted((p.market_id, p.side, p.quantity) for p in positions)
        print(f"📊 Kalshi active positions: {len(expected)}")
        print(f"💾 Database open positions: {len(actual)}")
        if actual != expected:
            print("⚠️ Holdings differ. Reconcile tickers, sides and quantities before continuing.")
            return False
        print("✅ Sync successful - counts match, including ticker, side and quantity.")
        return True
    except Exception as exc:
        print(f"❌ Could not verify positions ({type(exc).__name__}).")
        return False
    finally:
        await kalshi_client.close()
        await db_manager.close()


async def main():
    """Main function."""
    
    print("🔄 Position Database Sync Tool")
    print("=" * 50)
    print("This will sync your current Kalshi positions into the database")
    print("This replaces local position history, entry prices and stops. It cannot recover P&L.")
    print()
    
    # Run sync
    success = await sync_positions_to_database()
    
    if success:
        if not await verify_sync():
            print("\n❌ Local rows already replaced. Verification failed. Reconcile before continuing.")
            return False
        print("\n🎉 Position sync complete!")
    else:
        print("\n❌ Sync failed, no database rows changed - check errors above")

    return success


if __name__ == "__main__":
    sys.exit(0 if asyncio.run(main()) else 1)
