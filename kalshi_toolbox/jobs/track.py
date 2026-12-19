"""
Position Tracking Job

This job monitors open positions and implements smart exit strategies:
- Market resolution (original)
- Stop-loss exits
- Take-profit exits  
- Time-based exits
- Confidence-based exits
"""
import asyncio
from datetime import datetime
from typing import Optional

from kalshi_toolbox.config.trading_mode import run_blocks_write
from kalshi_toolbox.utils.database import DatabaseManager, Position, TradeLog
from kalshi_toolbox.utils.logging_setup import setup_logging, get_trading_logger
from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.utils.market_prices import get_market_prices
from kalshi_toolbox.utils.settlement import final_settlement, final_yes_value

_warned_unresolved: set = set()


def _settlement_price(side: str, result, settlement_value, status: str) -> Optional[float]:
    """Only final payouts are authoritative. Earlier results may be disputed."""
    yes = final_yes_value(status, result, settlement_value)
    if yes is None or side not in ("YES", "NO", "yes", "no"):
        return None
    return float(yes if side.upper() == "YES" else 1 - yes)


async def should_exit_position(
    position: Position, 
    current_yes_price: Optional[float], 
    current_no_price: Optional[float], 
    market_status: str,
    market_result: str = None,
    settlement_value: Optional[object] = None,
) -> tuple[bool, str, float]:
    """
    Determine if position should be exited based on smart exit strategies.
    
    Returns:
        (should_exit, exit_reason, exit_price)
    """
    current_price = current_yes_price if position.side == "YES" else current_no_price
    
    # 1. Market resolution: only an authoritative outcome settles a row. A bid on
    # a closed/determined/finalized book is stale, and the market may still settle
    # the other way, so with no outcome book nothing and retry next cycle. Closed
    # markets take no orders, so the stop/time/profit exits cannot run either.
    # The same holds for every non-active status (disputed, amended, initialized,
    # inactive, unknown): only 'active' runs the price-based exits below.
    if str(market_status or '').lower() != 'active':
        settled = _settlement_price(position.side, market_result, settlement_value, market_status)
        if settled is None:
            key = (position.market_id, position.side)
            if key not in _warned_unresolved:
                _warned_unresolved.add(key)
                get_trading_logger("track_positions").warning(
                    f"{position.market_id} is {market_status} with no authoritative "
                    f"result (result={market_result!r}, settlement_value_dollars="
                    f"{settlement_value!r}); leaving {position.side} row open."
                )
            return False, "", 0.0
        return True, "market_resolution", settled

    # No usable price (empty book reads as 0 / None): every price-based exit
    # below would act on a false price, so do nothing and retry next cycle.
    if current_price is None or current_price <= 0:
        get_trading_logger("track_positions").warning(
            f"No bid for {position.side} side of {position.market_id} "
            f"(price={current_price}); skipping exit checks, will not sell."
        )
        return False, "", 0.0

    stop_loss_price = position.stop_loss_price
    take_profit_price = position.take_profit_price
    if position.side == "NO" and (stop_loss_price or take_profit_price):
        # NO rows written before the held-price fix store inverted levels (stop
        # above entry, take-profit below), and at the clamped 0.01/0.99 bounds
        # old and new rows look alike, so never trust stored NO levels:
        # recompute them from entry, as run_tracking does for unset levels.
        levels = await calculate_dynamic_exit_levels(position)
        stop_loss_price = levels["stop_loss_price"] if stop_loss_price else None
        take_profit_price = levels["take_profit_price"] if take_profit_price else None

    # 2. Stop-loss exit; all prices are the held contract's own price
    if stop_loss_price:
        from kalshi_toolbox.utils.stop_loss_calculator import StopLossCalculator
        
        should_trigger = StopLossCalculator.is_stop_loss_triggered(
            position_side=position.side,
            entry_price=position.entry_price,
            current_price=current_price,
            stop_loss_price=stop_loss_price
        )
        
        if should_trigger:
            # Calculate the actual loss to log it
            expected_pnl = StopLossCalculator.calculate_pnl_at_stop_loss(
                entry_price=position.entry_price,
                stop_loss_price=stop_loss_price,
                quantity=position.quantity,
                side=position.side
            )
            return True, f"stop_loss_triggered_pnl_{expected_pnl:.2f}", current_price
    
    # 3. Take-profit exit: the held contract's price rose to the target
    if take_profit_price:
        if current_price >= take_profit_price:
            return True, "take_profit", current_price
    
    # 4. Time-based exit
    if position.max_hold_hours:
        hours_held = (datetime.now() - position.timestamp).total_seconds() / 3600
        if hours_held >= position.max_hold_hours:
            return True, "time_based", current_price
    
    # 5. Emergency exit for positions without stop-loss (legacy positions)
    if not position.stop_loss_price:
        # Calculate emergency stop-loss at 10% loss
        from kalshi_toolbox.utils.stop_loss_calculator import StopLossCalculator
        emergency_stop = StopLossCalculator.calculate_simple_stop_loss(
            entry_price=position.entry_price,
            side=position.side,
            stop_loss_pct=0.10  # 10% emergency stop
        )
        
        emergency_triggered = StopLossCalculator.is_stop_loss_triggered(
            position_side=position.side,
            entry_price=position.entry_price,
            current_price=current_price,
            stop_loss_price=emergency_stop
        )
        
        if emergency_triggered:
            return True, "emergency_stop_loss_10pct", current_price
    
    # 6. Confidence-based exit (placeholder - would need re-analysis)
    # This would require periodic re-analysis, which we're avoiding for cost reasons
    # Could be implemented as a separate, less frequent job
    
    return False, "", current_price

async def calculate_dynamic_exit_levels(position: Position) -> dict:
    """Calculate smart exit levels."""
    from kalshi_toolbox.utils.stop_loss_calculator import StopLossCalculator
    
    # Use the centralized stop-loss calculator
    exit_levels = StopLossCalculator.calculate_stop_loss_levels(
        entry_price=position.entry_price,
        side=position.side,
        confidence=position.confidence or 0.7,
        market_volatility=0.2,  # Default volatility estimate
        time_to_expiry_days=30.0  # Default time estimate
    )
    
    return exit_levels

async def run_tracking(db_manager: Optional[DatabaseManager] = None, live: bool = False):
    """
    Enhanced position tracking with smart exit strategies and sell limit orders.
    
    Args:
        db_manager: Optional DatabaseManager instance for testing.
        live: False (default) never calls place_order/cancel_order and makes NO DB write on
            any exit path (log lines only); a live=1 row may be a real holding. True sends
            and records real sells.
    """
    logger = get_trading_logger("position_tracking")
    if type(live) is not bool or (live and run_blocks_write()):
        logger.error("Invalid tracking mode. No exit work performed.")
        return
    logger.info("Starting enhanced position tracking job with sell limit orders.")

    if db_manager is None:
        db_manager = DatabaseManager()
        await db_manager.initialize()

    kalshi_client = KalshiClient()

    try:
        # Step 0: book fills of exit sells that rested in earlier cycles, so a
        # filled exit closes here and never reaches the settlement log below.
        from kalshi_toolbox.jobs.execute import (place_profit_taking_orders, place_stop_loss_orders,
                                      reconcile_resting_exit)
        # A terminal IOC can leave contracts open without a resting order.
        # Never use a different threshold to try again in this same pass.
        handled_markets: set[str] = set()
        for position in (await db_manager.get_open_live_positions()) if live else []:
            if position.exit_order_id:
                handled_markets.add(position.market_id)
                try:
                    await reconcile_resting_exit(position, kalshi_client, db_manager)
                except Exception as e:
                    logger.error(f"Resting exit reconcile failed for {position.market_id}: {e}")

        # Step 1: Place sell limit orders for profit-taking and stop-loss
        
        logger.info("🎯 Checking for profit-taking opportunities...")
        profit_results = await place_profit_taking_orders(
            db_manager=db_manager,
            kalshi_client=kalshi_client,
            profit_threshold=0.20,  # 20% profit target
            live=live,
            handled_markets=handled_markets,
        )
        
        logger.info("🛡️ Checking for stop-loss protection...")
        stop_loss_results = await place_stop_loss_orders(
            db_manager=db_manager,
            kalshi_client=kalshi_client,
            stop_loss_threshold=-0.15,  # 15% stop loss
            live=live,
            handled_markets=handled_markets,
        )
        
        total_sell_orders = profit_results['orders_placed'] + stop_loss_results['orders_placed']
        if total_sell_orders > 0:
            logger.info(f"📈 SELL LIMIT ORDERS SUMMARY: {total_sell_orders} orders placed")
            logger.info(f"   Profit-taking: {profit_results['orders_placed']} orders")
            logger.info(f"   Stop-loss: {stop_loss_results['orders_placed']} orders")
        
        # Step 2: Continue with existing position tracking (market resolution, etc.)
        open_positions = await db_manager.get_open_live_positions()

        if not open_positions:
            logger.info("No open positions to track.")
            return

        logger.info(f"Found {len(open_positions)} open positions to track.")

        resolution_exits = 0       # markets that auto-settled — no sell order needed
        exit_sell_orders_placed = 0  # sell orders we successfully placed
        exit_sell_failures = 0       # exits we tried to execute but couldn't place a sell
        for position in open_positions:
            try:
                # Get current market data
                market_response = await kalshi_client.get_market(position.market_id)
                market_data = market_response.get('market', {})

                if not market_data:
                    logger.warning(f"Could not retrieve market data for {position.market_id}. Skipping.")
                    continue

                if market_data.get('ticker', position.market_id) != position.market_id:
                    logger.warning("Mismatched market response. Leaving the position open.")
                    continue
                evidence = None
                if str(market_data.get('status') or '').strip().lower() == 'finalized':
                    evidence = final_settlement(market_data, position.market_id, position.timestamp)
                    if evidence is None or evidence.yes_value is None:
                        logger.warning("Final settlement could not be verified. Position left open.")
                        continue

                # Current prices in dollars: the bid, since that is what a sell fills at
                yes_bid, _, no_bid, _ = get_market_prices(market_data)
                current_yes_price = yes_bid
                current_no_price = no_bid
                market_status = market_data.get('status', 'unknown')
                market_result = market_data.get('result')  # Market resolution result
                settlement_value = market_data.get('settlement_value_dollars')
                
                # If position doesn't have exit strategy set, calculate defaults
                if not position.stop_loss_price and not position.take_profit_price:
                    logger.info(f"Setting up exit strategy for position {position.market_id}")
                    exit_levels = await calculate_dynamic_exit_levels(position)
                    
                    # Update position with exit strategy (this would need a new DB method)
                    # For now, we'll apply them dynamically
                    position.stop_loss_price = exit_levels["stop_loss_price"]
                    position.take_profit_price = exit_levels["take_profit_price"] 
                    position.max_hold_hours = exit_levels["max_hold_hours"]
                    position.target_confidence_change = exit_levels["target_confidence_change"]

                # Check if position should be exited (market resolution, time-based, etc.)
                should_exit, exit_reason, exit_price = await should_exit_position(
                    position, current_yes_price, current_no_price, market_status, market_result,
                    settlement_value
                )

                if should_exit:
                    logger.info(
                        f"Exiting position {position.market_id} due to {exit_reason}. "
                        f"Entry: {position.entry_price:.3f}, Exit: {exit_price:.3f}"
                    )

                    # For non-resolution exits, place a real sell order on Kalshi
                    # before touching the DB. Kalshi auto-settles resolved markets,
                    # so we skip order placement only in the market_resolution case.
                    is_resolution = (exit_reason == "market_resolution")

                    if is_resolution and position.exit_order_id:
                        # An exit sell is stored and was not booked this cycle (reads
                        # failing, or still unreconciled): its fills may already have sold
                        # these contracts. Booking settlement for the full quantity would
                        # count them twice and close the row with the sale unrecorded.
                        logger.warning(
                            f"Not booking settlement for {position.market_id}: exit order "
                            f"{position.exit_order_id} is stored but not reconciled; "
                            f"leaving the position open until its fills are booked.")
                        continue

                    if not is_resolution:
                        if live and position.market_id in handled_markets:
                            continue
                        # Sanity guard: a $0 exit on an active market means we're
                        # working from bad market data. Refuse to write a phantom
                        # close — was the source of issue #49.
                        if exit_price <= 0.0:
                            logger.error(
                                f"Refusing to close {position.market_id}: exit_price={exit_price:.3f} "
                                f"on non-resolution exit ({exit_reason}). Likely missing market data; "
                                f"will retry next cycle."
                            )
                            exit_sell_failures += 1
                            continue

                        from kalshi_toolbox.jobs.execute import (place_sell_limit_order,
                                                      log_paper_exit)
                        if not live:
                            if log_paper_exit(position, exit_price, exit_reason):
                                exit_sell_orders_placed += 1
                            else:
                                exit_sell_failures += 1
                            continue
                        order = {}
                        handled_markets.add(position.market_id)
                        await place_sell_limit_order(
                            position=position,
                            limit_price=exit_price,
                            db_manager=db_manager,
                            kalshi_client=kalshi_client,
                            order_out=order,
                            live=live,
                            reason=exit_reason,
                        )
                        if order:
                            exit_sell_orders_placed += 1
                        else:
                            exit_sell_failures += 1
                        continue

                    if not live:
                        logger.info(f"PAPER: would record {position.market_id} closed via "
                                    f"{exit_reason}; no DB write in paper mode.")
                        continue

                    # Calculate PnL
                    pnl = (exit_price - position.entry_price) * position.quantity

                    if evidence is None:
                        logger.warning("Missing settlement evidence. Keeping the position open.")
                        continue
                    # Use the ledger's original timezone convention for older local entries.
                    exit_time = evidence.at.astimezone(position.timestamp.tzinfo)
                    if position.timestamp.tzinfo is None:
                        exit_time = exit_time.replace(tzinfo=None)
                    trade_log = TradeLog(
                        market_id=position.market_id,
                        side=position.side,
                        entry_price=position.entry_price,
                        exit_price=exit_price,
                        quantity=position.quantity,
                        pnl=pnl,
                        entry_timestamp=position.timestamp,
                        exit_timestamp=exit_time,
                        rationale=f"{position.rationale} | EXIT: {exit_reason}",
                        # A strategy label by itself cannot establish order ownership.
                        strategy=None,
                    )

                    # Only market resolution reaches here: Kalshi settles it, no sell.
                    if not await db_manager.record_partial_exit(
                        position.id, trade_log, position.quantity, status="closed", expected=position,
                    ):
                        logger.warning("Position changed during settlement. Recheck before booking.")
                        continue

                    if is_resolution:
                        resolution_exits += 1
                    logger.info(
                        f"Position for market {position.market_id} closed via {exit_reason}. "
                        f"PnL: ${pnl:.2f}"
                    )
                else:
                    # Log current position status for monitoring
                    current_price = current_yes_price if position.side == "YES" else current_no_price
                    unrealized_pnl = (current_price - position.entry_price) * position.quantity
                    hours_held = (datetime.now() - position.timestamp).total_seconds() / 3600
                    
                    logger.debug(
                        f"Position {position.market_id} status: "
                        f"Entry: {position.entry_price:.3f}, Current: {current_price:.3f}, "
                        f"Unrealized P&L: ${unrealized_pnl:.2f}, Hours held: {hours_held:.1f}"
                    )

            except Exception as e:
                logger.error(f"Failed to process position for market {position.market_id}.", error=str(e))

        logger.info(
            f"Position tracking completed. "
            f"Profit/SL sell orders: {total_sell_orders}, "
            f"Resolution exits: {resolution_exits}, "
            f"Exit sell orders placed: {exit_sell_orders_placed}, "
            f"Exit failures (still open): {exit_sell_failures}"
        )

    except Exception as e:
        logger.error("Error in position tracking job.", error=str(e), exc_info=True)
    finally:
        await kalshi_client.close()

if __name__ == "__main__":
    setup_logging()
    asyncio.run(run_tracking())
