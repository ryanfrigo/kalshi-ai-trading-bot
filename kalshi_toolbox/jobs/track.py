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
import time
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

from kalshi_toolbox.config.trading_mode import run_blocks_write
from kalshi_toolbox.utils.database import DatabaseManager, Position, TradeLog
from kalshi_toolbox.utils.logging_setup import setup_logging, get_trading_logger
from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.utils.balances import money_math, whole_cent_limit
from kalshi_toolbox.utils.market_quote import active_quote, confirm_exit_bid, market_row
from kalshi_toolbox.utils.order_evidence import order_path_id
from kalshi_toolbox.utils.settlement import final_settlement, final_yes_value

_warned_unresolved: set = set()


def _settlement_price(side: str, result, settlement_value, status: str) -> Optional[float]:
    """Only final payouts are authoritative. Earlier results may be disputed."""
    yes = final_yes_value(status, result, settlement_value)
    if yes is None or side not in ("YES", "NO", "yes", "no"):
        return None
    return float(yes if side.upper() == "YES" else money_math().subtract(1, yes))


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
    if str(market_status or "").lower() != "active":
        settled = _settlement_price(position.side, market_result, settlement_value, market_status)
        if settled is None:
            key = (position.market_id, position.side)
            if key not in _warned_unresolved:
                _warned_unresolved.add(key)
                get_trading_logger("track_positions").warning(
                    "No verified final payout. Leaving the position open."
                )
            return False, "", 0.0
        return True, "market_resolution", settled

    # No usable price (empty book reads as 0 / None): every price-based exit
    # below would act on a false price, so do nothing and retry next cycle.
    if current_price is None or current_price <= 0:
        get_trading_logger("track_positions").warning(
            "No usable bid. Skipping price-based exit checks."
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
            stop_loss_price=stop_loss_price,
        )

        if should_trigger:
            # Calculate the actual loss to log it
            expected_pnl = StopLossCalculator.calculate_pnl_at_stop_loss(
                entry_price=position.entry_price,
                stop_loss_price=stop_loss_price,
                quantity=position.quantity,
                side=position.side,
            )
            return True, f"stop_loss_triggered_pnl_{expected_pnl:.2f}", current_price

    # 3. Take-profit exit: the held contract's price rose to the target
    if take_profit_price:
        if current_price >= take_profit_price:
            return True, "take_profit", current_price

    # 4. Time-based exit
    if position.max_hold_hours:
        if type(position.max_hold_hours) is not int or position.max_hold_hours <= 0:
            raise ValueError("Invalid holding period")
        opened = position.timestamp.astimezone(timezone.utc)
        hours_held = (datetime.now(timezone.utc) - opened).total_seconds() / 3600
        if hours_held >= position.max_hold_hours:
            return True, "time_based", current_price

    # 5. Emergency exit for positions without stop-loss (legacy positions)
    if not position.stop_loss_price:
        # Calculate emergency stop-loss at 10% loss
        from kalshi_toolbox.utils.stop_loss_calculator import StopLossCalculator

        emergency_stop = StopLossCalculator.calculate_simple_stop_loss(
            entry_price=position.entry_price,
            side=position.side,
            stop_loss_pct=0.10,  # 10% emergency stop
        )

        emergency_triggered = StopLossCalculator.is_stop_loss_triggered(
            position_side=position.side,
            entry_price=position.entry_price,
            current_price=current_price,
            stop_loss_price=emergency_stop,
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
        time_to_expiry_days=30.0,  # Default time estimate
    )

    return exit_levels


async def _review_position(position, client, db, live, handled_markets, logger) -> str:
    """Consume one snapshot. Settlement and active bids require different evidence."""
    from kalshi_toolbox.jobs.execute import log_paper_exit, place_sell_limit_order

    if position.side not in ("YES", "NO"):
        raise ValueError("Unknown held side")
    decision = position
    ticker = order_path_id(position.market_id)
    started = time.monotonic()
    data = market_row(await client.get_market(ticker), ticker)
    status = data.get("status")
    evidence = None
    quote = None
    yes = no = None
    if status == "active":
        quote = active_quote(data, ticker, started=started)
        yes_bid, no_bid = quote.at_touch("yes", "sell"), quote.at_touch("no", "sell")
        yes = float(yes_bid) if yes_bid is not None else None
        no = float(no_bid) if no_bid is not None else None
        if position.stop_loss_price is None and position.take_profit_price is None:
            levels = await calculate_dynamic_exit_levels(position)
            # Use derived levels only for this decision. The claim compares
            # the original stored fields and rejects intervening edits.
            decision = replace(
                position,
                **{
                    name: levels[name]
                    for name in (
                        "stop_loss_price",
                        "take_profit_price",
                        "max_hold_hours",
                        "target_confidence_change",
                    )
                    if getattr(position, name) is None
                },
            )
    elif str(status).strip().lower() == "finalized":
        evidence = final_settlement(data, ticker, position.timestamp)
        if evidence is None or evidence.yes_value is None:
            logger.warning("Final settlement could not be verified. Position left open.")
            return "review"

    exit_now, reason, price = await should_exit_position(
        decision, yes, no, status, data.get("result"), data.get("settlement_value_dollars")
    )
    if not exit_now:
        return "open"
    if position.exit_order_id is not None:
        # Some contracts may already have sold. Neither submit again nor book
        # settlement until the earlier order has been reconciled.
        logger.warning("An existing exit still needs reconciliation. Position left open.")
        return "review"

    if reason != "market_resolution":
        if live and ticker in handled_markets:
            return "handled"
        if quote is None or not 0 < price < 1:
            return "review"
        bid = await confirm_exit_bid(client, quote, position.side.lower())
        if whole_cent_limit(price) != bid.cents:
            return "review"
        if not live:
            return "preview" if log_paper_exit(position, price, reason) else "review"

        handled_markets.add(ticker)
        order = {}
        await place_sell_limit_order(
            position=position,
            limit_price=price,
            db_manager=db,
            kalshi_client=client,
            order_out=order,
            live=True,
            reason=reason,
            bid=bid,
        )
        return "receipt" if order else "review"

    if evidence is None or (live and run_blocks_write()):
        return "review"
    if not live:
        logger.info("Paper settlement preview. Position unchanged.")
        return "preview"
    ctx = money_math()
    payout = evidence.yes_value
    if position.side == "NO":
        payout = ctx.subtract(1, payout)
    if Decimal(str(price)) != payout:
        return "review"
    entry, size = Decimal(str(position.entry_price)), Decimal(str(position.quantity))
    if not (entry.is_finite() and 0 < entry < 1 and size.is_finite() and size > 0):
        return "review"
    pnl = ctx.multiply(ctx.subtract(payout, entry), size)
    # Older rows store local wall times. Preserve the original convention.
    exit_time = evidence.at.astimezone(position.timestamp.tzinfo)
    if position.timestamp.tzinfo is None:
        exit_time = exit_time.replace(tzinfo=None)
    log = TradeLog(
        market_id=ticker,
        side=position.side,
        entry_price=position.entry_price,
        exit_price=price,
        quantity=position.quantity,
        pnl=float(pnl),
        entry_timestamp=position.timestamp,
        exit_timestamp=exit_time,
        rationale=f"{position.rationale} | EXIT: {reason}",
        # A strategy label alone cannot establish order ownership.
        strategy=None,
    )
    if not await db.record_partial_exit(
        position.id,
        log,
        position.quantity,
        status="closed",
        expected=position,
    ):
        logger.warning("Position changed during settlement. Recheck before booking.")
        return "review"
    return "settled"


async def run_tracking(db_manager: Optional[DatabaseManager] = None, live: bool = False):
    """Review recorded holdings. Paper mode never dispatches or books an exit."""
    from kalshi_toolbox.jobs.execute import (
        place_profit_taking_orders,
        place_stop_loss_orders,
        reconcile_resting_exit,
    )

    logger = get_trading_logger("position_tracking")
    if type(live) is not bool or (live and run_blocks_write()):
        logger.error("Invalid tracking mode. No exit work performed.")
        return
    if db_manager is None:
        db_manager = DatabaseManager()
        await db_manager.initialize()
    client = KalshiClient()
    try:
        # Do not try a different threshold on a previously tracked order,
        # even if its receipt leaves some contracts open.
        handled: set[str] = set()
        for row in (await db_manager.get_open_live_positions()) if live else []:
            if row.exit_order_id is not None:
                handled.add(row.market_id)
                try:
                    await reconcile_resting_exit(row, client, db_manager)
                except Exception:
                    logger.error("Existing exit reconciliation failed. Check the original request.")

        await place_profit_taking_orders(
            db_manager=db_manager,
            kalshi_client=client,
            profit_threshold=0.20,
            live=live,
            handled_markets=handled,
        )
        await place_stop_loss_orders(
            db_manager=db_manager,
            kalshi_client=client,
            stop_loss_threshold=-0.15,
            live=live,
            handled_markets=handled,
        )
        needs_review = False
        for row in await db_manager.get_open_live_positions():
            try:
                # Snapshot before external reads. The database checks original
                # terms under its write lock before accepting a claim or payout.
                outcome = await _review_position(
                    replace(row),
                    client,
                    db_manager,
                    live,
                    handled,
                    logger,
                )
                if outcome == "review":
                    needs_review = True
            except Exception:
                needs_review = True
        if needs_review:
            logger.warning("Tracking incomplete. Inspect market evidence and unresolved requests.")
    except Exception:
        logger.error("Position tracking failed. Review records before taking further action.")
    finally:
        await client.close()


if __name__ == "__main__":
    setup_logging()
    asyncio.run(run_tracking())
