"""Coordinate the experimental quoting strategy and directional entry paths."""

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.clients.xai_client import XAIClient
from kalshi_toolbox.utils.database import DatabaseManager, Market, Position
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.config.trading_mode import entry_mode, trading_scope
from kalshi_toolbox.utils.logging_setup import get_trading_logger
from kalshi_toolbox.utils.market_prices import get_market_prices

from kalshi_toolbox.strategies.market_making import AdvancedMarketMaker
from kalshi_toolbox.strategies.portfolio.models import DirectionalActivity
from kalshi_toolbox.strategies.portfolio.immediate import holds_or_rests_opposite_side
from kalshi_toolbox.strategies.portfolio_optimization import (
    AdvancedPortfolioOptimizer, 
    MarketOpportunity, 
    PortfolioAllocation,
    create_market_opportunities_from_markets,
)


@dataclass
class TradingSystemConfig:
    """Configuration for the unified trading system."""
    # Capital allocation across strategies
    market_making_allocation: float = 0.30  # 30% for market making
    directional_trading_allocation: float = 0.70  # 70% for directional positions (LLM-driven)
    arbitrage_allocation: float = 0.00      # 0% for arbitrage opportunities
    
    # Risk management
    max_portfolio_volatility: float = 0.20  # 20% max portfolio vol
    max_correlation_exposure: float = 0.70  # Max 70% in correlated positions
    max_single_position: float = 0.15  # Max 15% in any single position
    
    # Performance targets
    target_sharpe_ratio: float = 2.0
    target_annual_return: float = 0.30  # 30% annual target
    max_drawdown_limit: float = 0.15  # 15% max drawdown
    
    # Rebalancing
    rebalance_frequency_hours: int = 6  # Rebalance every 6 hours
    profit_taking_threshold: float = 0.25  # Take profits at 25%
    loss_cutting_threshold: float = 0.10  # Cut losses at 10%


@dataclass
class TradingSystemResults:
    """Per-cycle observations. Portfolio risk fields describe the plan only."""
    # Market making results
    market_making_orders: int = 0
    market_making_exposure: float = 0.0
    market_making_expected_profit: float = 0.0
    
    # Directional trading results
    directional_positions: int = 0
    directional_exposure: float = 0.0
    directional_expected_return: float = 0.0
    
    # Portfolio metrics
    total_capital_used: float = 0.0
    portfolio_expected_return: Optional[float] = None
    portfolio_sharpe_ratio: float = 0.0
    portfolio_volatility: float = 0.0
    
    # Risk metrics
    max_portfolio_drawdown: float = 0.0
    correlation_score: float = 0.0
    diversification_ratio: float = 0.0
    
    # Performance
    total_positions: int = 0
    capital_efficiency: float = 0.0  # % of capital used
    expected_annual_return: Optional[float] = None

    directional_previews: int = 0
    directional_allocations: int = 0
    directional_planned_cost: float = 0.0
    market_making_previews: int = 0
    market_making_preview_notional: float = 0.0
    market_making_reviews: int = 0

    def activity_summary(self) -> str:
        """Counts only. Keep amounts, tickers and model estimates out of the summary."""
        return (
            f"{self.directional_positions} confirmed directional entries, "
            f"{self.directional_allocations} planned allocations, "
            f"{self.directional_previews} entry previews, "
            f"{self.market_making_orders} maker quotes acknowledged, "
            f"{self.market_making_previews} quote previews, "
            f"{self.market_making_reviews} for review on the maker side"
        )


class UnifiedAdvancedTradingSystem:
    """
    Runs the example strategies together under one capital budget.
    
    Default allocation as passed by `jobs/trade.py`: 40% market making,
    50% directional, 10% reserved for arbitrage (not implemented).

    Features:
    - No time restrictions (trade any deadline)
    - Dynamic position sizing (Kelly Criterion Extension)
    - Risk parity allocation (equal risk contribution)
    """
    
    def __init__(
        self,
        db_manager: DatabaseManager,
        kalshi_client: KalshiClient,
        xai_client: XAIClient,
        config: Optional[TradingSystemConfig] = None
    ):
        self.db_manager = db_manager
        self.kalshi_client = kalshi_client
        self.xai_client = xai_client
        self.config = config or TradingSystemConfig()
        self.logger = get_trading_logger("unified_trading_system")
        
        # 🚨 DYNAMIC CAPITAL: Will be set by async_initialize() from actual Kalshi balance
        self.total_capital = 100  # Temporary default, will be updated by async_initialize()
        
        # OLD HARDCODED WAY (REMOVED):
        # self.total_capital = getattr(settings.trading, 'total_capital', 10000)
        self.last_rebalance = datetime.now()
        self.system_metrics = {}

        self.market_maker = None
        self.portfolio_optimizer = None
        
        # Capital allocation will be set by async_initialize() after getting actual balance

    async def async_initialize(self):
        """
        Asynchronously initialize the trading system by fetching the current balance
        from Kalshi and setting the total capital.
        """
        try:
            # Get total portfolio value (cash + current positions)
            balance_response = await self.kalshi_client.get_balance()
            available_cash = balance_response.get('balance', 0) / 100  # Convert cents to dollars

            # Get current positions to calculate total portfolio value
            # Kalshi API v2 returns portfolio_value in balance response (in cents)
            total_position_value = balance_response.get('portfolio_value', 0) / 100  # Convert cents to dollars

            # Also log active positions for visibility
            positions_response = await self.kalshi_client.get_positions()
            event_positions = positions_response.get('event_positions', []) if isinstance(positions_response, dict) else []
            active_positions = [p for p in event_positions if float(p.get('event_exposure_dollars', '0')) > 0]
            if active_positions:
                self.logger.info(f"📊 Active positions: {len(active_positions)}")
                for pos in active_positions:
                    ticker = pos.get('event_ticker', '?')
                    exposure = float(pos.get('event_exposure_dollars', '0'))
                    pnl = float(pos.get('realized_pnl_dollars', '0'))
                    self.logger.info(f"  📌 {ticker}: exposure=${exposure:.2f}, realized_pnl=${pnl:.2f}")

            # Total portfolio value is the basis for all allocations
            total_portfolio_value = available_cash + total_position_value
            self.total_capital = total_portfolio_value

            self.logger.info(f"💰 PORTFOLIO VALUE: Cash=${available_cash:.2f} + Positions=${total_position_value:.2f} = Total=${self.total_capital:.2f}")

            if self.total_capital < 10:  # Minimum $10 to trade
                self.logger.warning(f"⚠️ Total capital too low: ${self.total_capital:.2f} - may limit trading")

        except Exception as e:
            self.logger.error(f"Failed to read portfolio value; capital set to 0, no new buys: {e}")
            self.total_capital = 0  # Unreadable balance must not invent capital

        # Update capital allocation based on actual balance
        self.market_making_capital = self.total_capital * self.config.market_making_allocation
        self.directional_capital = self.total_capital * self.config.directional_trading_allocation
        self.arbitrage_capital = self.total_capital * self.config.arbitrage_allocation

        # Initialize strategy modules with actual capital
        self.market_maker = AdvancedMarketMaker(self.db_manager, self.kalshi_client, self.xai_client)
        self.portfolio_optimizer = AdvancedPortfolioOptimizer(self.db_manager, self.kalshi_client, self.xai_client)

        self.logger.info(f"🎯 CAPITAL ALLOCATION: Market Making=${self.market_making_capital:.2f}, Directional=${self.directional_capital:.2f}, Arbitrage=${self.arbitrage_capital:.2f}")

    async def execute_unified_trading_strategy(self) -> TradingSystemResults:
        """Keep paper runs read-only across model waits and concurrent branches."""
        mode = entry_mode()
        if mode is None:
            self.logger.error("Inconsistent trading mode. Cycle skipped.")
            return TradingSystemResults()
        with trading_scope(mode):
            return await self._run_cycle()

    async def _run_cycle(self) -> TradingSystemResults:
        """Keep receipts separate from plans even if optimization fails."""
        entries = DirectionalActivity()
        self.logger.info("Executing unified trading strategy")
        
        try:
            # A paper run must leave unresolved exchange requests untouched.
            if settings.trading.live_trading_enabled is True:
                from kalshi_toolbox.jobs.execute import reconcile_stale_failed_rows
                await reconcile_stale_failed_rows(self.db_manager, self.kalshi_client)

            # Step 0: Check and enforce position limits AND cash reserves
            from kalshi_toolbox.utils.position_limits import PositionLimitsManager
            from kalshi_toolbox.utils.cash_reserves import CashReservesManager, is_cash_emergency
            
            limits_manager = PositionLimitsManager(self.db_manager, self.kalshi_client)
            cash_manager = CashReservesManager(self.db_manager, self.kalshi_client)
            
            # Check position limits
            limits_status = await limits_manager.get_position_limits_status()
            self.logger.info(f"📊 POSITION LIMITS STATUS: {limits_status['status']} ({limits_status['position_utilization']})")
            
            # Check cash reserves
            cash_status = await cash_manager.get_cash_status()
            self.logger.info(f"💰 CASH RESERVES STATUS: {cash_status.get('status')} ({cash_status.get('reserve_percentage', 0.0):.1f}%)")
            
            # Handle cash emergency first (higher priority)
            if cash_status.get('emergency_status', True):  # missing key (ERROR status) = emergency
                self.logger.warning(f"🚨 CASH EMERGENCY: {cash_status.get('recommendations', cash_status.get('message'))}")
                emergency_action = await cash_manager.handle_cash_emergency()
                if emergency_action.action_type == 'halt_trading':
                    self.logger.critical(f"🛑 TRADING HALTED DUE TO CASH EMERGENCY: {emergency_action.reason}")
                    return TradingSystemResults()  # Return empty results
                elif emergency_action.action_type == 'close_positions':
                    self.logger.warning(f"⚠️ Need to close {emergency_action.positions_to_close} positions for cash reserves")
            
            # Enforce position limits if needed (after cash check)
            if limits_status['status'] in ['OVER_LIMIT', 'WARNING']:
                self.logger.info(f"⚠️  Position limits enforcement needed: {limits_status['recommendations']}")
                enforcement_result = await limits_manager.enforce_position_limits()
                if enforcement_result['action'] == 'positions_closed':
                    self.logger.info(f"✅ CLOSED {enforcement_result['positions_closed']} positions to meet limits")
            
            markets = await self.db_manager.get_eligible_markets(
                volume_min=200, max_days_to_expiry=365,
            )
            if not markets:
                self.logger.warning("No markets available for trading")
                return TradingSystemResults()
            
            self.logger.info(f"Analyzing {len(markets)} markets across all strategies")
            
            # Step 2: Parallel strategy analysis
            market_making_results, portfolio_allocation = await asyncio.gather(
                self._execute_market_making_strategy(markets),
                self._execute_directional_trading_strategy(markets, entries=entries),
            )
            
            # Step 3: Execute arbitrage opportunities
            arbitrage_results = await self._execute_arbitrage_strategy(markets)
            
            # Step 4: Compile results
            results = self._compile_unified_results(
                market_making_results, portfolio_allocation, arbitrage_results, entries=entries,
            )
            await self._manage_risk_and_rebalance(results)
            return results
            
        except Exception:
            self.logger.error("Cycle interrupted. Reconcile before retrying.")
            return self._compile_unified_results({}, None, {}, entries=entries)

    async def _execute_market_making_strategy(self, markets: List[Market]) -> Dict:
        """
        Execute market making strategy for spread profits.
        """
        try:
            self.logger.info(f"🎯 Executing Market Making Strategy on {len(markets)} markets")
            
            # Analyze market making opportunities
            opportunities = await self.market_maker.analyze_market_making_opportunities(markets)
            
            if not opportunities:
                self.logger.warning("No market making opportunities found")
                return {'orders_placed': 0, 'expected_profit': 0.0}
            
            # Filter to top opportunities within capital allocation
            max_opportunities = int(self.market_making_capital / 100)  # $100 per opportunity
            top_opportunities = opportunities[:max_opportunities]
            
            # Execute market making
            results = await self.market_maker.execute_market_making_strategy(
                top_opportunities, capital=self.market_making_capital
            )
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error in market making strategy: {e}")
            return {'orders_placed': 0, 'expected_profit': 0.0}

    async def _execute_directional_trading_strategy(
        self, markets: List[Market], *, entries: Optional[DirectionalActivity] = None,
    ) -> PortfolioAllocation:
        """Return the optimizer plan independently of recorded entry activity."""
        try:
            opportunities = await create_market_opportunities_from_markets(
                markets, self.xai_client, self.kalshi_client,
                self.db_manager, self.directional_capital, entries=entries,
            )
            if not opportunities:
                return self.portfolio_optimizer._empty_allocation()

            original_capital = self.portfolio_optimizer.total_capital
            try:
                self.portfolio_optimizer.total_capital = self.directional_capital
                allocation = await self.portfolio_optimizer.optimize_portfolio(opportunities)
            finally:
                self.portfolio_optimizer.total_capital = original_capital

            if allocation and allocation.allocations:
                executed = await self._execute_portfolio_allocations(allocation, opportunities)
                if entries is not None:
                    entries.fills += executed["positions_created"]
                    entries.previews += executed["paper_previews"]
                    entries.gross += executed["total_capital_used"]
            return allocation
        except Exception:
            self.logger.error("Directional planning interrupted. Check earlier entries.")
            return self.portfolio_optimizer._empty_allocation()

    async def _execute_portfolio_allocations(
        self, 
        allocation: PortfolioAllocation, 
        opportunities: List[MarketOpportunity]
    ) -> Dict:
        """
        Convert portfolio allocations to actual Position objects and execute them.
        """
        results = {
            'positions_created': 0,
            'paper_previews': 0,
            'total_capital_used': 0.0,
            'successful_executions': 0,
            'failed_executions': 0
        }
        
        try:
            from kalshi_toolbox.jobs.execute import process_candidate
            
            for market_id, allocation_fraction in allocation.allocations.items():
                try:
                    # Find the corresponding opportunity first to determine intended side
                    opportunity = next((opp for opp in opportunities if opp.market_id == market_id), None)
                    if not opportunity:
                        self.logger.warning(f"Could not find opportunity for {market_id}")
                        continue
                    
                    # Determine the intended side based on edge direction
                    intended_side = "YES" if opportunity.edge > 0 else "NO"
                    
                    # 🚨 ONLY SKIP if we already have a position on the EXACT same market_id AND side
                    existing_position = await self.db_manager.get_position_by_market_and_side(market_id, intended_side)
                    
                    if existing_position:
                        self.logger.info(f"⏭️ SKIPPING {market_id} {intended_side} - exact position already exists (likely from immediate trade)")
                        continue
                    
                    # Never open the opposite side of a market we hold or rest: YES + NO
                    # pays exactly $1, so holding both locks in the spread plus two fees.
                    if await self._holds_or_rests_opposite_side(market_id, intended_side):
                        self.logger.info(f"⏭️ SKIPPING {market_id} {intended_side} - opposite side already held or resting")
                        continue
                    self.logger.info(f"📊 {market_id} - New {intended_side} position")
                    
                    # Calculate initial position size
                    initial_position_value = allocation_fraction * self.directional_capital
                    
                    # Check position limits and adjust if needed
                    from kalshi_toolbox.utils.position_limits import check_can_add_position
                    
                    can_add_position, limit_reason = await check_can_add_position(
                        initial_position_value, self.db_manager, self.kalshi_client
                    )
                    
                    if not can_add_position:
                        # Instead of blocking, try to find a smaller position size that fits
                        self.logger.info(f"⚠️ Position size ${initial_position_value:.2f} exceeds limits, attempting to reduce...")
                        
                        # Try progressively smaller position sizes
                        for reduction_factor in [0.8, 0.6, 0.4, 0.2, 0.1]:
                            reduced_position_value = initial_position_value * reduction_factor
                            can_add_reduced, reduced_reason = await check_can_add_position(
                                reduced_position_value, self.db_manager, self.kalshi_client
                            )
                            
                            if can_add_reduced:
                                initial_position_value = reduced_position_value
                                self.logger.info(f"✅ Position size reduced to ${initial_position_value:.2f} to fit limits")
                                break
                        else:
                            # If even the smallest size doesn't fit, check if it's due to position count
                            from kalshi_toolbox.utils.position_limits import PositionLimitsManager
                            limits_manager = PositionLimitsManager(self.db_manager, self.kalshi_client)
                            current_positions = await limits_manager._get_position_count()
                            
                            if current_positions >= limits_manager.max_positions:
                                self.logger.info(f"❌ POSITION COUNT LIMIT: {current_positions}/{limits_manager.max_positions} positions - cannot add new position")
                                results['failed_executions'] += 1
                                continue
                            else:
                                self.logger.info(f"❌ POSITION SIZE LIMIT: Even minimum size ${initial_position_value * 0.1:.2f} exceeds limits")
                                results['failed_executions'] += 1
                                continue
                    
                    position_value = initial_position_value
                    self.logger.info(f"✅ POSITION LIMITS OK FOR ALLOCATION: ${position_value:.2f}")
                    
                    # Check cash reserves for this allocation
                    from kalshi_toolbox.utils.cash_reserves import check_can_trade_with_cash_reserves
                    
                    can_trade_reserves, reserves_reason = await check_can_trade_with_cash_reserves(
                        position_value, self.db_manager, self.kalshi_client
                    )
                    
                    if not can_trade_reserves:
                        self.logger.info(f"❌ CASH RESERVES BLOCK ALLOCATION: {market_id} - {reserves_reason}")
                        results['failed_executions'] += 1
                        continue
                    
                    self.logger.info(f"✅ CASH RESERVES OK FOR ALLOCATION: {market_id}")
                    
                    # Get current market data
                    market_data = await self.kalshi_client.get_market(market_id)
                    if not market_data:
                        self.logger.warning(f"Could not get market data for {market_id}")
                        continue
                    
                    # FIXED: Extract from nested 'market' object
                    market_info = market_data.get('market', {})
                    
                    # Price the intended side at its live ask. get_market_prices handles
                    # API v2 (dollars) and legacy (cents); a missing quote skips the
                    # market rather than defaulting to 50c.
                    _yb, yes_ask, _nb, no_ask = get_market_prices(market_info)
                    price = yes_ask if intended_side == "YES" else no_ask
                    if price <= 0:
                        self.logger.warning(f"No usable {intended_side} ask for {market_id}, skipping")
                        results['failed_executions'] += 1
                        continue

                    if market_info.get('status') not in ('active', 'open'):
                        self.logger.info(f"⏭️ SKIPPING {market_id} - market status {market_info.get('status')}")
                        results['failed_executions'] += 1
                        continue

                    # The optimizer's edge came from the mid-price at discovery, but the buy
                    # lifts the live ask. Never pay the bot's own estimate or more. NaN
                    # compares false, so it skips too.
                    own_probability = (
                        opportunity.predicted_probability if intended_side == "YES"
                        else 1 - opportunity.predicted_probability
                    )
                    if not price < own_probability:
                        self.logger.info(f"⏭️ SKIPPING {market_id} {intended_side} - ask {price:.2f} is not below own estimate {own_probability:.2f}")
                        results['failed_executions'] += 1
                        continue

                    # Calculate quantity
                    quantity = int(position_value / price)
                    if quantity < 1:
                        # One contract costs more than this allotment; never round up past it.
                        self.logger.info(f"⏭️ SKIPPING {market_id} {intended_side} - allotment ${position_value:.2f} cannot buy 1 contract @ ${price:.2f}")
                        continue
                    
                    # Calculate proper stop-loss levels
                    from kalshi_toolbox.utils.stop_loss_calculator import StopLossCalculator
                    
                    # Calculate time to expiry for the market
                    time_to_expiry_days = 30  # Default fallback
                    try:
                        market_obj = next((m for m in opportunities if m.market_id == market_id), None)
                        if market_obj:
                            time_to_expiry_days = getattr(market_obj, 'time_to_expiry', 30)
                    except Exception:
                        pass  # keep 30-day default
                    
                    exit_levels = StopLossCalculator.calculate_stop_loss_levels(
                        entry_price=price,
                        side=intended_side,
                        confidence=opportunity.confidence,
                        market_volatility=0.2,  # Default volatility estimate
                        time_to_expiry_days=time_to_expiry_days
                    )
                    
                    # Create Position object
                    position = Position(
                        market_id=market_id,
                        side=intended_side,
                        entry_price=price,
                        quantity=quantity,
                        timestamp=datetime.now(),
                        rationale=f"Portfolio optimization allocation: {allocation_fraction:.1%} of capital. Edge: {opportunity.edge:.3f}, Confidence: {opportunity.confidence:.3f}, Stop: {exit_levels['stop_loss_pct']}%",
                        confidence=opportunity.confidence,
                        live=False,  # Will be set to True after execution
                        strategy="portfolio_optimization",
                        
                        # Enhanced exit strategy
                        stop_loss_price=exit_levels['stop_loss_price'],
                        take_profit_price=exit_levels['take_profit_price'],
                        max_hold_hours=exit_levels['max_hold_hours'],
                        target_confidence_change=exit_levels['target_confidence_change']
                    )
                    
                    live_mode = getattr(settings.trading, "live_trading_enabled", False)
                    success = await process_candidate(
                        position, live_mode, self.db_manager, self.kalshi_client
                    )
                    if success is None:
                        continue
                    if not live_mode:
                        results['paper_previews'] += int(success)
                    elif success is True and position.live is True:
                        results['successful_executions'] += 1
                        results['positions_created'] += 1
                        results['total_capital_used'] += position.quantity * position.entry_price
                    else:
                        results['failed_executions'] += 1
                        self.logger.error("Entry unconfirmed. Review before retrying.")

                except Exception as e:
                    self.logger.error(f"Error executing allocation for {market_id}: {e}")
                    results['failed_executions'] += 1
                    continue
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error in portfolio allocation execution: {e}")
            return results

    async def _holds_or_rests_opposite_side(self, market_id: str, intended_side: str) -> bool:
        return await holds_or_rests_opposite_side(
            self.db_manager, self.kalshi_client, market_id, intended_side
        )

    async def _execute_arbitrage_strategy(self, markets: List[Market]) -> Dict:
        """
        Execute arbitrage opportunities (placeholder for future implementation).
        """
        try:
            # TODO: Implement cross-market arbitrage detection
            # This could include:
            # - Kalshi vs Polymarket price differences
            # - Related market arbitrage (correlated events)
            # - Temporal arbitrage (same event, different expiries)
            
            self.logger.info("🎯 Arbitrage opportunities analysis (future feature)")
            return {
                'arbitrage_trades': 0,
                'arbitrage_profit': 0.0,
                'arbitrage_exposure': 0.0
            }
            
        except Exception as e:
            self.logger.error(f"Error in arbitrage strategy: {e}")
            return {'arbitrage_trades': 0, 'arbitrage_profit': 0.0}

    def _compile_unified_results(
        self,
        market_making_results: Dict,
        portfolio_allocation: Optional[PortfolioAllocation],
        arbitrage_results: Dict,
        *,
        entries: Optional[DirectionalActivity] = None,
    ) -> TradingSystemResults:
        """Count confirmed directional entries independently of quotes and plans.

        Maker profit is in dollars and plan return is a ratio. There is no
        observed portfolio return or common holding period to annualize.
        The arbitrage placeholder provides no fill evidence.
        """
        activity = entries if entries is not None else DirectionalActivity()
        quotes = market_making_results
        results = TradingSystemResults(
            market_making_orders=quotes.get("orders_placed", 0),
            market_making_exposure=quotes.get("total_exposure", 0.0),
            market_making_expected_profit=quotes.get("expected_profit", 0.0),
            market_making_previews=quotes.get("quotes_previewed", 0),
            market_making_preview_notional=quotes.get("preview_notional", 0.0),
            market_making_reviews=quotes.get("orders_for_review", 0),
            directional_positions=activity.fills,
            directional_exposure=activity.gross,
            directional_previews=activity.previews,
            total_capital_used=activity.gross,
            total_positions=activity.fills,
            capital_efficiency=activity.gross / self.total_capital if self.total_capital > 0 else 0.0,
        )
        plan = portfolio_allocation
        if plan is not None:
            results.directional_allocations = len(plan.allocations)
            results.directional_planned_cost = plan.total_capital_used
            results.directional_expected_return = plan.expected_portfolio_return
            results.portfolio_sharpe_ratio = plan.portfolio_sharpe
            results.portfolio_volatility = plan.portfolio_volatility
            results.max_portfolio_drawdown = plan.max_portfolio_drawdown
            results.correlation_score = 1.0 - plan.diversification_ratio
            results.diversification_ratio = plan.diversification_ratio
        return results

    async def _manage_risk_and_rebalance(self, results: TradingSystemResults):
        """
        Manage risk and rebalance portfolio if needed.
        """
        try:
            # Check risk constraints
            risk_violations = []
            
            if results.portfolio_volatility > self.config.max_portfolio_volatility:
                risk_violations.append(f"Portfolio vol {results.portfolio_volatility:.1%} > limit {self.config.max_portfolio_volatility:.1%}")
            
            if results.max_portfolio_drawdown > self.config.max_drawdown_limit:
                risk_violations.append(f"Max drawdown {results.max_portfolio_drawdown:.1%} > limit {self.config.max_drawdown_limit:.1%}")
            
            if results.correlation_score > self.config.max_correlation_exposure:
                risk_violations.append(f"Correlation {results.correlation_score:.1%} > limit {self.config.max_correlation_exposure:.1%}")
            
            if risk_violations:
                self.logger.warning(f"⚠️  Risk violations detected: {risk_violations}")
                # TODO: Implement automatic position sizing reduction
            
            # Check if rebalancing is needed
            time_since_rebalance = datetime.now() - self.last_rebalance
            if time_since_rebalance.total_seconds() > (self.config.rebalance_frequency_hours * 3600):
                self.logger.info("🔄 Portfolio rebalancing triggered")
                # TODO: Implement rebalancing logic
                self.last_rebalance = datetime.now()
            
        except Exception as e:
            self.logger.error(f"Error in risk management: {e}")


    def get_system_performance_summary(self) -> Dict:
        """
        Get comprehensive system performance summary.
        """
        try:
            # Get individual strategy performance

            # 🚨 FIX: Check if market_maker is initialized (not None)
            if self.market_maker:
                mm_performance = self.market_maker.get_performance_summary()
            else:
                # Provide a safe, empty default if not yet initialized
                mm_performance = {'status': 'Uninitialized', 'net_profit': 0.0, 'orders_count': 0}

            market_making_allocation = getattr(self.config, 'market_making_allocation', 0.0)
            directional_trading_allocation = getattr(self.config, 'directional_trading_allocation', 0.0)
            arbitrage_allocation = getattr(self.config, 'arbitrage_allocation', 0.0)

            return {
                'system_status': 'active' if self.market_maker else 'pending_init',
                'total_capital': self.total_capital,
                'capital_allocation': {
                    # Use the allocation from the config, not the dynamic capital attributes
                    'market_making': market_making_allocation,
                    'directional': directional_trading_allocation,
                    'arbitrage': arbitrage_allocation
                },
                'market_making_performance': mm_performance,
                'last_rebalance': self.last_rebalance.isoformat(),
                'risk_limits': {
                    'max_volatility': self.config.max_portfolio_volatility,
                    'max_drawdown': self.config.max_drawdown_limit,
                    'max_correlation': self.config.max_correlation_exposure
                }
            }

        except Exception as e:
            self.logger.error(f"Error getting performance summary: {e}")
            return {}


async def run_unified_trading_system(
    db_manager: DatabaseManager,
    kalshi_client: KalshiClient,
    xai_client: XAIClient,
    config: Optional[TradingSystemConfig] = None
) -> TradingSystemResults:
    """
    Main entry point for the unified advanced trading system.
    
    Runs market making and directional trading under one capital budget.
    """
    logger = get_trading_logger("unified_trading_main")
    
    try:
        logger.info("Starting unified trading system")
        
        # Initialize system
        trading_system = UnifiedAdvancedTradingSystem(
            db_manager, kalshi_client, xai_client, config
        )
        
        # 🚨 CRITICAL: Initialize with dynamic balance from Kalshi
        await trading_system.async_initialize()
        
        # Execute unified strategy
        results = await trading_system.execute_unified_trading_strategy()
        
        logger.info(results.activity_summary())
        return results
        
    except Exception as e:
        logger.error(f"Error in unified trading system: {e}")
        return TradingSystemResults()
