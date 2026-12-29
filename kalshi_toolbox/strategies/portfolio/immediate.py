"""Immediate-trade evaluation.

Converts raw markets into scored MarketOpportunity objects (with fast AI
predictions) and decides single-market immediate trades. Split out of the
former 1,300-line portfolio_optimization.py.
"""

import logging
import math
from fractions import Fraction
import numpy as np
from datetime import datetime
from time import time
from typing import List, Optional, Tuple

from kalshi_toolbox.utils.database import DatabaseManager, Market, Position
from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.clients.xai_client import XAIClient
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.utils.funding import budget_cents, read_funding, valid_fractions
from kalshi_toolbox.utils.logging_setup import get_trading_logger
from kalshi_toolbox.utils.entry_receipts import entry_quote
from kalshi_toolbox.utils.market_evidence import exit_bids, market_for_ticker
from kalshi_toolbox.utils.position_sizing import binary_market_payout_odds, kelly_fraction

from kalshi_toolbox.strategies.portfolio.directional_quote import clears_margin, directional_quote
from kalshi_toolbox.strategies.portfolio.models import DirectionalActivity, MarketOpportunity


async def holds_or_rests_opposite_side(
    db_manager: DatabaseManager,
    kalshi_client: KalshiClient,
    market_id: str,
    intended_side: str,
) -> bool:
    """True if we hold (DB or exchange) or have a resting order for the other side.

    Fails closed: an unreadable positions or resting-orders read counts as "yes".
    """
    from kalshi_toolbox.jobs.execute import _order_outcome
    from kalshi_toolbox.utils.market_prices import signed_position
    opposite = "NO" if intended_side == "YES" else "YES"
    try:
        if await db_manager.get_position_by_market_and_side(market_id, opposite):
            return True
        # Read positions directly: _held_on_side returns None for both "flat"
        # and "read failed", which would let a read error pass as not held.
        presp = await kalshi_client.get_positions(ticker=market_id)
        rows = presp.get("market_positions") if isinstance(presp, dict) else None
        if not isinstance(rows, list):
            return True
        mine = [r for r in rows if isinstance(r, dict) and r.get("ticker") == market_id]
        if len(mine) > 1:
            return True
        if mine:
            signed = signed_position(mine[0])
            if not math.isfinite(signed):
                return True
            if (signed < 0 if opposite == "NO" else signed > 0):
                return True
        resp = await kalshi_client.get_orders(ticker=market_id, status="resting")
        orders = resp.get("orders") if isinstance(resp, dict) else None
        if not isinstance(orders, list):
            return True
        if resp.get("cursor") and len(orders) >= 100:  # full page: there may be more
            return True
        for o in orders:
            if isinstance(o, dict) and o.get("ticker") == market_id:
                outcome = _order_outcome(o)
                if outcome is None or outcome == opposite.lower():
                    return True
        return False
    except Exception as e:
        get_trading_logger("immediate_trading").warning(
            f"Opposite-side check failed for {market_id} ({e}); skipping"
        )
        return True


async def clears_exit_stop(position: Position, market_data: object) -> bool:
    """True if the held side's bid is at least 1c above the stop that tracking will use.

    Entries fill at the ask and jobs/track.py compares the stop with the bid, so a
    wide spread sells a new position on the first pass. Tracking recomputes NO
    levels from the entry price and ignores the stored ones. A missing or
    unreadable bid counts as "no".
    """
    from kalshi_toolbox.jobs.track import calculate_dynamic_exit_levels
    stop = position.stop_loss_price
    if position.side == "NO":
        stop = (await calculate_dynamic_exit_levels(position))["stop_loss_price"]
    try:
        yes_bid, no_bid = exit_bids(market_for_ticker(market_data, position.market_id))
    except ValueError:
        return False
    bid = yes_bid if position.side == "YES" else no_bid
    return bid > 0 and bid - stop >= 0.01 - 1e-9


def _coerce_volume(value) -> float:
    """float(volume), or NaN when missing/invalid so the liquidity gate fails closed."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float('nan')
    return v if math.isfinite(v) else float('nan')


async def create_market_opportunities_from_markets(
    markets: List[Market],
    xai_client: XAIClient,
    kalshi_client: KalshiClient,
    db_manager: DatabaseManager = None,
    total_capital: float = 0,
    *, entries: Optional[DirectionalActivity] = None,
) -> List[MarketOpportunity]:
    """
    Convert Market objects to MarketOpportunity objects with all required metrics.
    """
    logger = get_trading_logger("portfolio_opportunities")
    opportunities = []
    if db_manager is not None and entries is None:
        entries = DirectionalActivity()
    
    # Limit markets to prevent excessive AI costs and focus on best opportunities
    max_markets_to_analyze = 10  # REDUCED: More selective (was 20, now 10) to focus on highest quality
    if len(markets) > max_markets_to_analyze:
        # Sort by volume and take top markets
        markets = sorted(markets, key=lambda m: m.volume, reverse=True)[:max_markets_to_analyze]
        logger.info(f"Limited to top {max_markets_to_analyze} markets by volume for AI analysis")
    
    for market in markets:
        try:
            # Get current market data
            market_data = await kalshi_client.get_market(market.market_id)
            if not market_data:
                continue
            
            quote = entry_quote(market_data, ticker=market.market_id, side="yes")
            if quote.yes_bid <= 0:
                continue
            market_prob = float((Fraction(str(quote.yes_bid)) + Fraction(quote.cents, 100)) / 2)
            expiry = getattr(market, "expiration_ts", None)
            if expiry is not None and (type(expiry) not in (int, float) or not math.isfinite(expiry)):
                continue
            deadlines = [value for value in (expiry, quote.close) if value is not None]
            end = min(deadlines) if deadlines else None
            if end is not None and end <= time():
                continue

            # Skip markets with extreme prices (too risky for portfolio)
            if market_prob < 0.05 or market_prob > 0.95:
                continue
            
            # Get REAL AI prediction using fast analysis
            predicted_prob, confidence = await _get_fast_ai_prediction(
                market, xai_client, market_prob
            )
            
            # If AI analysis failed, skip this market
            if predicted_prob is None or confidence is None:
                logger.warning(f"AI analysis failed for {market.market_id}, skipping")
                continue
            
            # Calculate metrics
            edge = predicted_prob - market_prob
            expected_return = abs(edge) * confidence
            volatility = np.sqrt(market_prob * (1 - market_prob))
            max_loss = market_prob if edge > 0 else (1 - market_prob)
            
            # The prediction may have taken longer than the remaining trading window.
            time_to_expiry = (end - time()) / 86400 if end is not None else 30.0
            if time_to_expiry <= 0:
                continue

            # Apply the edge filter
            from kalshi_toolbox.utils.edge_filter import EdgeFilter
            edge_result = EdgeFilter.calculate_edge(predicted_prob, market_prob, confidence)
            
            if edge_result.passes_filter:  # Must pass 10% edge filter
                opportunity = MarketOpportunity(
                    market_id=market.market_id,
                    market_title=market.title,
                    predicted_probability=predicted_prob,
                    market_probability=market_prob,
                    confidence=confidence,
                    edge=edge,
                    volatility=volatility,
                    expected_return=expected_return,
                    max_loss=max_loss,
                    time_to_expiry=time_to_expiry,
                    correlation_score=0.0,
                    kelly_fraction=0.0,
                    fractional_kelly=0.0,
                    risk_adjusted_fraction=0.0,
                    sharpe_ratio=0.0,
                    sortino_ratio=0.0,
                    max_drawdown_contribution=0.0,
                    volume=_coerce_volume(getattr(market, 'volume', None))
                )
                
                # Add edge filter results to opportunity
                opportunity.edge = edge_result.edge_magnitude  # Use filtered edge
                opportunity.edge_percentage = edge_result.edge_percentage
                opportunity.recommended_side = edge_result.side
                
                opportunities.append(opportunity)
                logger.info(f"✅ EDGE APPROVED: {market.market_id} - Edge: {edge_result.edge_percentage:.1%} ({edge_result.side}), Confidence: {confidence:.1%}, Reason: {edge_result.reason}")
                
                # IMMEDIATE TRADING: Place trade for strong opportunities
                if db_manager is not None and budget_cents(total_capital):
                    await _evaluate_immediate_trade(
                        opportunity, db_manager, kalshi_client, total_capital, entries=entries,
                    )
            else:
                logger.info(f"❌ EDGE FILTERED: {market.market_id} - {edge_result.reason}")
            
        except Exception as e:
            logger.error(f"Error creating opportunity from {market.market_id}: {e}")
            continue
    
    logger.info(f"Created {len(opportunities)} opportunities from {len(markets)} markets")
    return opportunities

async def _evaluate_immediate_trade(
    opportunity: MarketOpportunity, 
    db_manager: DatabaseManager, 
    kalshi_client: KalshiClient, 
    total_capital: float,
    *, entries: Optional[DirectionalActivity] = None,
) -> None:
    """
    Evaluate if an opportunity should be traded immediately.
    For strong opportunities, place trade right away instead of waiting for batch optimization.
    """
    logger = get_trading_logger("immediate_trading")  # Move logger definition to the top
    
    try:
        # Use enhanced edge filtering for immediate trading decisions
        from kalshi_toolbox.utils.edge_filter import EdgeFilter
        
        # Check if opportunity meets immediate trading criteria using edge filter
        should_trade, trade_reason, edge_result = EdgeFilter.should_trade_market(
            ai_probability=opportunity.predicted_probability,
            market_probability=opportunity.market_probability,
            confidence=opportunity.confidence,
            additional_filters={
                # NaN (unknown) volume fails the gate downstream; never default to passing.
                'volume': opportunity.volume,
                'min_volume': settings.trading.min_volume,
                'time_to_expiry_days': opportunity.time_to_expiry,
                'max_time_to_expiry': settings.trading.max_time_to_expiry_days
            }
        )
        
        side = "NO" if opportunity.edge < 0 else "YES"
        midpoint = opportunity.market_probability
        strong_opportunity = (
            should_trade and edge_result.side == side
            and clears_margin(opportunity.predicted_probability, side, midpoint)
            and opportunity.confidence >= 0.60
            and opportunity.expected_return >= 0.05
        )

        if not strong_opportunity:
            return  # Not strong enough for immediate action
        
        # Check position limits and get maximum allowed position size
        from kalshi_toolbox.utils.position_limits import check_can_add_position
        
        # A passed strategy limit can only shrink the available cash basis.
        cap = budget_cents(total_capital)
        multiplier = settings.trading.kelly_fraction
        maximum = settings.trading.max_single_position
        if not cap or not valid_fractions([multiplier]) or not valid_fractions([maximum]):
            return
        try:
            funding = await read_funding(kalshi_client)
        except Exception:
            logger.warning("Funding evidence unavailable. Skipping immediate entry.")
            return
        available_cash = funding.cash / 100
        basis = min(funding.cash, cap) / 100
        fraction = _calculate_simple_kelly(opportunity)
        initial_position_size = min(
            fraction * multiplier * basis,
            maximum * basis,
            0.8 * available_cash,
        )
        if initial_position_size <= 0:
            return

        # Check position limits with actual calculated size
        can_add_position, limit_reason = await check_can_add_position(
            initial_position_size, db_manager, kalshi_client
        )
        
        if not can_add_position:
            # Instead of blocking, try to find a smaller position size that fits
            logger.info(f"⚠️ Position size ${initial_position_size:.2f} exceeds limits, attempting to reduce...")
            
            # Try progressively smaller position sizes
            for reduction_factor in [0.8, 0.6, 0.4, 0.2, 0.1]:
                reduced_position_size = initial_position_size * reduction_factor
                can_add_reduced, reduced_reason = await check_can_add_position(
                    reduced_position_size, db_manager, kalshi_client
                )
                
                if can_add_reduced:
                    initial_position_size = reduced_position_size
                    logger.info(f"✅ Position size reduced to ${initial_position_size:.2f} to fit limits")
                    break
            else:
                # If even the smallest size doesn't fit, check if it's due to position count
                from kalshi_toolbox.utils.position_limits import PositionLimitsManager
                limits_manager = PositionLimitsManager(db_manager, kalshi_client)
                current_positions = await limits_manager._get_position_count()
                
                if current_positions >= limits_manager.max_positions:
                    logger.info(f"❌ POSITION COUNT LIMIT: {current_positions}/{limits_manager.max_positions} positions - cannot add new position")
                    return
                else:
                    logger.info(f"❌ POSITION SIZE LIMIT: Even minimum size ${initial_position_size * 0.1:.2f} exceeds limits")
                    return
        
        logger.info(f"✅ POSITION LIMITS OK FOR IMMEDIATE TRADE: ${initial_position_size:.2f}")
        
        # Check if we already have a position in this market
        import aiosqlite
        async with aiosqlite.connect(db_manager.db_path) as db:
            cursor = await db.execute(
                "SELECT COUNT(*) FROM positions WHERE market_id = ? AND status != 'voided'",
                (opportunity.market_id,)
            )
            result = await cursor.fetchone()
            position_count = result[0] if result else 0
        
        if position_count > 0:
            logger.info(f"⏭️ Skipping immediate trade for {opportunity.market_id} - position already exists")
            return
        
        # Strong opportunity: trade now
        logger.info(f"IMMEDIATE TRADE: {opportunity.market_id} - Edge: {opportunity.edge:.1%}, Confidence: {opportunity.confidence:.1%}")
        
        # Use the position size that was already calculated and validated above
        position_size = initial_position_size
        
        logger.info(f"💰 Using validated position size: ${position_size:.2f}")
        
        # Final cash reserves check with actual calculated size
        from kalshi_toolbox.utils.cash_reserves import check_can_trade_with_cash_reserves
        
        can_trade_reserves, reserves_reason = await check_can_trade_with_cash_reserves(
            position_size, db_manager, kalshi_client
        )
        
        if not can_trade_reserves:
            logger.info(f"❌ CASH RESERVES CHECK FAILED: {opportunity.market_id} - {reserves_reason}")
            return
        
        logger.info(f"✅ CASH RESERVES APPROVED: ${position_size:.2f} - {reserves_reason}")
        
        # The positions table can't see a compounder or manual trade, so ask the exchange.
        # YES + NO pays exactly $1: holding both locks in the spread plus two fees.
        if await holds_or_rests_opposite_side(db_manager, kalshi_client, opportunity.market_id, side):
            logger.info(f"⏭️ Skipping {opportunity.market_id} {side} - opposite side already held or resting")
            return

        try:
            market_data = await kalshi_client.get_market(opportunity.market_id)
            quote = directional_quote(
                market_data, ticker=opportunity.market_id, side=side,
                yes_forecast=opportunity.predicted_probability, budget_dollars=position_size,
            )
        except Exception:
            logger.info("Skipping immediate entry. Quote or position budget unavailable.")
            return
        entry_price = quote.limit_cents / 100
        shares = quote.quantity

        # Calculate proper stop-loss levels
        from kalshi_toolbox.utils.stop_loss_calculator import StopLossCalculator
        
        exit_levels = StopLossCalculator.calculate_stop_loss_levels(
            entry_price=entry_price,
            side=side,
            confidence=opportunity.confidence,
            market_volatility=opportunity.volatility,
            time_to_expiry_days=opportunity.time_to_expiry
        )
        
        # Create position directly
        from kalshi_toolbox.jobs.execute import process_candidate
        
        position = Position(
            market_id=opportunity.market_id,
            side=side,
            quantity=shares,
            entry_price=entry_price,
            live=False,  # Will be set to True ONLY after successful execution
            timestamp=datetime.now(),
            rationale=f"IMMEDIATE TRADE: Edge={opportunity.edge_percentage:.1%} ({opportunity.recommended_side}), Conf={opportunity.confidence:.1%}, Kelly={fraction:.1%}, Stop={exit_levels['stop_loss_pct']}%",
            strategy="immediate_portfolio_optimization",
            
            # Enhanced exit strategy
            stop_loss_price=exit_levels['stop_loss_price'],
            take_profit_price=exit_levels['take_profit_price'],
            max_hold_hours=exit_levels['max_hold_hours'],
            target_confidence_change=exit_levels['target_confidence_change']
        )
        
        if not await clears_exit_stop(position, market_data):
            logger.info(f"Skipping {opportunity.market_id} {side}: the bid is missing or too close to the stop")
            return

        live_mode = getattr(settings.trading, "live_trading_enabled", False)
        entries = entries if entries is not None else DirectionalActivity()
        hold = entries.reserve(basis, shares, entry_price)
        if not hold:
            return
        success = await process_candidate(position, live_mode, db_manager, kalshi_client)
        if success is True and live_mode and position.live is True:
            entries.fills += 1
            entries.gross += position.quantity * position.entry_price
        elif success is True and not live_mode:
            entries.previews += 1
        elif live_mode is False:
            entries.committed_cents -= hold
        elif success is False and live_mode:
            logger.error("Immediate entry unconfirmed. Review before retrying.")

    except Exception as e:
        logger.error(f"Error in immediate trade evaluation for {opportunity.market_id}: {e}")

def _calculate_simple_kelly(opportunity: MarketOpportunity) -> float:
    """Calculate simple Kelly fraction for immediate trading.

    Uses the shared kernel (kalshi_toolbox/utils/position_sizing.py); this wrapper owns
    the side selection (YES on positive edge, NO otherwise), the 20% cap, and
    a zero size when the quote cannot support a payout calculation.
    """
    try:
        # A NaN/inf/out-of-[0,1] price or probability is corrupt data, not a
        # degenerate price: size 0, never the 5% fallback.
        for v in (opportunity.market_probability, opportunity.predicted_probability):
            if isinstance(v, bool) or not (math.isfinite(v) and 0.0 <= v <= 1.0):
                return 0.0

        if not 0 < opportunity.market_probability < 1 or not math.isfinite(opportunity.edge):
            return 0.0
        if opportunity.edge > 0:  # Betting YES
            p = opportunity.predicted_probability
            b = binary_market_payout_odds(opportunity.market_probability, bet_yes=True)
        else:  # Betting NO
            p = 1 - opportunity.predicted_probability
            b = binary_market_payout_odds(opportunity.market_probability, bet_yes=False)

        if b <= 0:
            return 0.0

        return min(kelly_fraction(p, b), 0.2)  # Cap at 20%

    except Exception:
        return 0.0


async def _get_fast_ai_prediction(
    market: Market,
    xai_client: XAIClient,
    market_price: float
) -> Tuple[Optional[float], Optional[float]]:
    """
    Get a fast AI prediction for a market without expensive analysis.
    Returns (predicted_probability, confidence) or (None, None) if failed.
    """
    try:
        # Create a simplified prompt for faster analysis
        prompt = f"""
        QUICK PREDICTION REQUEST
        
        Market: {market.title}
        Current YES price: {market_price:.2f}
        
        Provide a FAST prediction in JSON format:
        {{
            "probability": [0.0-1.0],
            "confidence": [0.0-1.0],
            "reasoning": "brief 1-2 sentence explanation"
        }}
        
        Focus on: probability estimate and your confidence level.
        """
        
        # Use AI analysis for portfolio optimization - higher tokens for reasoning models  
        response_text = await xai_client.get_completion(
            prompt,
            max_tokens=3000,  # Higher for reasoning models
            temperature=0.1   # Low temperature for consistency
        )
        
        # Check if AI response is None (API exhausted or failed)
        if response_text is None:
            logging.getLogger("portfolio_opportunities").info(f"AI analysis unavailable for {market.market_id} due to API limits")
            return None, None
        
        # Parse JSON from the response text
        try:
            import json
            import re
            
            # Try to extract JSON from the response
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                response = json.loads(json_str)
            else:
                # If no JSON found, try to parse the entire response
                response = json.loads(response_text)
            
            if response and isinstance(response, dict):
                probability = response.get('probability')
                confidence = response.get('confidence')
                
                # Validate values
                # bool is an int in Python: a JSON true must not read as probability 1.0.
                if (isinstance(probability, (int, float)) and not isinstance(probability, bool)
                        and 0 <= probability <= 1
                        and isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
                        and 0 <= confidence <= 1):
                    return float(probability), float(confidence)
            
        except (json.JSONDecodeError, ValueError) as json_error:
            logging.getLogger("portfolio_opportunities").warning(f"Failed to parse JSON from AI response for {market.market_id}: {json_error}")
            logging.getLogger("portfolio_opportunities").debug(f"Raw response: {response_text}")
        
        return None, None
        
    except Exception as e:
        logging.getLogger("portfolio_opportunities").error(f"Error in fast AI prediction for {market.market_id}: {e}")
        return None, None

