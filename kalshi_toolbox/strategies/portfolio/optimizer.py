"""Plan directional allocations from YES forecasts and midpoint prices.

The optimizer can leave capital unused. Neither a ranking fallback nor a
solver proposal may enlarge a market's adjusted fractional Kelly budget.
The caller still needs to validate the executable quote, fees and account.
"""

import math
from numbers import Real

import numpy as np
from typing import Dict, List
from scipy.optimize import minimize

from kalshi_toolbox.utils.database import DatabaseManager
from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.clients.xai_client import XAIClient
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.utils.logging_setup import get_trading_logger
from kalshi_toolbox.utils.position_sizing import binary_market_payout_odds, kelly_fraction

from kalshi_toolbox.strategies.portfolio.models import MarketOpportunity, PortfolioAllocation


MAX_PLANNED_TOTAL = 0.80
MAX_PLANNED_POSITION = 0.30


def _finite(*values: float) -> bool:
    return all(
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
        for value in values
    )


class AdvancedPortfolioOptimizer:
    """Plan bounded weights for distinct markets with signed YES edges."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        kalshi_client: KalshiClient,
        xai_client: XAIClient
    ):
        self.db_manager = db_manager
        self.kalshi_client = kalshi_client
        self.xai_client = xai_client
        self.logger = get_trading_logger("portfolio_optimizer")
        
        # Portfolio parameters
        self.total_capital = getattr(settings.trading, 'total_capital', 10000)
        self.max_position_fraction = getattr(settings.trading, 'max_single_position', 0.25)
        self.min_position_size = getattr(settings.trading, 'min_position_size', 5)
        self.kelly_fraction_multiplier = getattr(settings.trading, 'kelly_fraction', 0.25)  # Fractional Kelly
        
        # Risk management
        self.max_portfolio_volatility = getattr(settings.trading, 'max_volatility', 0.20)
        self.max_correlation = getattr(settings.trading, 'max_correlation', 0.70)
        self.target_sharpe_ratio = getattr(settings.trading, 'target_sharpe', 2.0)
        
        # Market regime detection
        self.market_state = "normal"  # normal, volatile, trending
        self.regime_lookback = 30  # days
        
        # Performance tracking
        self.historical_allocations = []
        self.realized_returns = []
        self.portfolio_metrics = {}

    async def optimize_portfolio(
        self, 
        opportunities: List[MarketOpportunity]
    ) -> PortfolioAllocation:
        """
        Main portfolio optimization using advanced Kelly Criterion and risk parity.
        
        Process:
        1. Calculate Kelly fractions for each opportunity
        2. Apply risk adjustments and correlations
        3. Optimize using multi-objective function
        4. Apply risk constraints and position limits
        5. Return optimal allocation
        """
        self.logger.info(f"Optimizing portfolio across {len(opportunities)} opportunities")
        
        if not opportunities:
            return self._empty_allocation()
        
        try:
            # The execution caller looks up the first forecast by market ID.
            # Never pair one forecast's weight with a different forecast's side.
            ids = [opp.market_id for opp in opportunities]
            if len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i.strip() for i in ids):
                raise ValueError("Expected a unique ID for every market")
            limit = getattr(settings.trading, 'max_opportunities_per_batch', 50)
            if len(opportunities) > limit:
                opportunities = sorted(
                    opportunities, key=lambda x: x.confidence * x.expected_return, reverse=True
                )[:limit]

            # Step 1: Enhance opportunities with portfolio metrics
            enhanced_opportunities = await self._enhance_opportunities_with_metrics(opportunities)
            
            # Step 2: Detect market regime and adjust parameters
            await self._detect_market_regime()
            
            # Step 3: Calculate Kelly fractions
            kelly_fractions = self._calculate_kelly_fractions(enhanced_opportunities)
            
            # Step 4: Apply correlation adjustments
            correlation_matrix = await self._estimate_correlation_matrix(enhanced_opportunities)
            adjusted_fractions = self._apply_correlation_adjustments(kelly_fractions, correlation_matrix)
            
            if not adjusted_fractions:
                return self._empty_allocation()
            for opp in enhanced_opportunities:
                opp.risk_adjusted_fraction = adjusted_fractions[opp.market_id]

            # Step 5: Multi-objective optimization
            optimal_allocation = self._multi_objective_optimization(
                enhanced_opportunities, adjusted_fractions, correlation_matrix
            )
            
            # Step 6: Apply risk constraints
            final_allocation = self._apply_risk_constraints(optimal_allocation, enhanced_opportunities)
            
            # Step 7: Calculate portfolio metrics
            portfolio_metrics = self._calculate_portfolio_metrics(
                final_allocation, enhanced_opportunities, correlation_matrix
            )
            
            result = PortfolioAllocation(
                allocations=final_allocation,
                **portfolio_metrics
            )
            
            self.logger.info(
                f"Portfolio optimization complete: "
                f"Capital used: ${result.total_capital_used:.0f}, "
                f"Expected return: {result.expected_portfolio_return:.1%}, "
                f"Sharpe ratio: {result.portfolio_sharpe:.2f}"
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error in portfolio optimization: {e}")
            return self._empty_allocation()

    async def _enhance_opportunities_with_metrics(
        self, 
        opportunities: List[MarketOpportunity]
    ) -> List[MarketOpportunity]:
        """
        Enhance opportunities with additional portfolio metrics.
        """
        enhanced = []
        
        for opp in opportunities:
            try:
                # Calculate advanced metrics
                sharpe_ratio = self._calculate_sharpe_ratio(opp)
                sortino_ratio = self._calculate_sortino_ratio(opp)
                max_dd_contribution = self._estimate_max_drawdown_contribution(opp)
                
                # Create enhanced opportunity
                enhanced_opp = MarketOpportunity(
                    market_id=opp.market_id,
                    market_title=opp.market_title,
                    predicted_probability=opp.predicted_probability,
                    market_probability=opp.market_probability,
                    confidence=opp.confidence,
                    edge=opp.edge,
                    volatility=opp.volatility,
                    expected_return=opp.expected_return,
                    max_loss=opp.max_loss,
                    time_to_expiry=opp.time_to_expiry,
                    correlation_score=0.0,  # Will be calculated later
                    kelly_fraction=0.0,
                    fractional_kelly=0.0,
                    risk_adjusted_fraction=0.0,
                    sharpe_ratio=sharpe_ratio,
                    sortino_ratio=sortino_ratio,
                    max_drawdown_contribution=max_dd_contribution,
                    volume=getattr(opp, 'volume', float('nan'))
                )
                
                enhanced.append(enhanced_opp)
                
            except Exception as e:
                self.logger.error(f"Error enhancing opportunity {opp.market_id}: {e}")
                continue
        
        return enhanced

    def _calculate_kelly_fractions(self, opportunities: List[MarketOpportunity]) -> Dict[str, float]:
        """Compute a pre-fee ceiling on the same side the caller would buy."""
        kelly_fractions = {}

        for opp in opportunities:
            kelly_fractions[opp.market_id] = 0.0
            try:
                opp.kelly_fraction = opp.fractional_kelly = opp.risk_adjusted_fraction = 0.0
                forecast = opp.predicted_probability
                price = opp.market_probability
                if not (
                    _finite(forecast, price, opp.edge, opp.confidence, opp.time_to_expiry,
                            self.kelly_fraction_multiplier, self.max_position_fraction)
                    and 0 <= forecast <= 1 and 0 < price < 1
                    and 0 < opp.confidence <= 1 and opp.time_to_expiry > 0
                    and 0 < self.kelly_fraction_multiplier <= 1
                    and 0 < self.max_position_fraction <= 1
                    and ((forecast > price and opp.edge > 0) or (forecast < price and opp.edge < 0))
                ):
                    continue

                bet_yes = opp.edge > 0
                win_prob = forecast if bet_yes else 1 - forecast
                odds = binary_market_payout_odds(price, bet_yes=bet_yes)
                kelly_standard = kelly_fraction(win_prob, odds)
                if not _finite(kelly_standard) or kelly_standard <= 0:
                    continue

                # Apply Kelly Criterion Extension for dynamic markets
                # Adjust for market regime and time decay
                regime_multiplier = self._get_regime_multiplier()
                time_decay_factor = max(0.1, min(1.0, opp.time_to_expiry / 30))  # Decay over 30 days
                
                kelly_kce = kelly_standard * regime_multiplier * time_decay_factor
                
                # Apply confidence adjustment
                confidence_adjusted = kelly_kce * opp.confidence
                
                # Apply fractional Kelly (typically 25-50% of full Kelly)
                fractional_kelly = confidence_adjusted * self.kelly_fraction_multiplier
                
                # Ensure reasonable bounds
                final_kelly = max(0.0, min(self.max_position_fraction, fractional_kelly))
                
                # Store calculations
                opp.kelly_fraction = kelly_standard
                opp.fractional_kelly = fractional_kelly
                opp.risk_adjusted_fraction = final_kelly
                
                kelly_fractions[opp.market_id] = final_kelly
                
                self.logger.debug(
                    f"Kelly calculation for {opp.market_id}: "
                    f"Standard: {kelly_standard:.3f}, "
                    f"KCE: {kelly_kce:.3f}, "
                    f"Final: {final_kelly:.3f}"
                )
                
            except Exception as e:
                self.logger.error(f"Error calculating Kelly for {opp.market_id}: {e}")
                kelly_fractions[opp.market_id] = 0.0
        
        return kelly_fractions

    async def _estimate_correlation_matrix(
        self, 
        opportunities: List[MarketOpportunity]
    ) -> np.ndarray:
        """
        Estimate correlation matrix between markets for portfolio optimization.
        
        Uses multiple approaches:
        1. Category-based correlations
        2. Time-based correlations (similar expiry dates)
        3. Content similarity analysis
        4. Historical price correlations where available
        """
        n = len(opportunities)
        if n <= 1:
            return np.eye(1)
            
        correlation_matrix = np.eye(n)
        
        try:
            for i, opp1 in enumerate(opportunities):
                for j, opp2 in enumerate(opportunities):
                    if i != j:
                        correlation = await self._estimate_pairwise_correlation(opp1, opp2)
                        correlation_matrix[i, j] = correlation
                        
                        # Update correlation score in opportunity
                        opp1.correlation_score = max(opp1.correlation_score, abs(correlation))
            
            # Ensure matrix is positive semidefinite
            correlation_matrix = self._ensure_positive_semidefinite(correlation_matrix)
            
        except Exception as e:
            self.logger.error(f"Error estimating correlation matrix: {e}")
            correlation_matrix = np.eye(n)  # Fall back to identity matrix
        
        return correlation_matrix

    async def _estimate_pairwise_correlation(
        self, 
        opp1: MarketOpportunity, 
        opp2: MarketOpportunity
    ) -> float:
        """
        Estimate correlation between two market opportunities.
        """
        try:
            correlation = 0.0
            
            # 1. Category-based correlation (if markets are in same category)
            category_corr = await self._get_category_correlation(opp1.market_id, opp2.market_id)
            
            # 2. Time-based correlation (similar expiry times)
            time_diff = abs(opp1.time_to_expiry - opp2.time_to_expiry)
            time_corr = max(0, 1 - (time_diff / 30))  # Decay over 30 days
            
            # 3. Content similarity (use AI to assess)
            content_corr = await self._get_content_similarity(opp1, opp2)
            
            # 4. Volatility similarity
            vol_diff = abs(opp1.volatility - opp2.volatility)
            vol_corr = max(0, 1 - vol_diff)
            
            # Combine correlations with weights
            correlation = (
                0.4 * category_corr +
                0.2 * time_corr +
                0.3 * content_corr +
                0.1 * vol_corr
            )
            
            # Cap maximum correlation
            correlation = min(self.max_correlation, correlation)
            
            return correlation
            
        except Exception as e:
            self.logger.error(f"Error estimating pairwise correlation: {e}")
            return 0.1  # Small default correlation

    def _apply_correlation_adjustments(
        self, 
        kelly_fractions: Dict[str, float], 
        correlation_matrix: np.ndarray
    ) -> Dict[str, float]:
        """
        Adjust Kelly fractions based on correlations to reduce portfolio risk.
        
        High correlations reduce effective diversification, so we scale down allocations
        to highly correlated markets.
        """
        n = len(kelly_fractions)
        if n < 2:
            return kelly_fractions.copy()
        if correlation_matrix.shape != (n, n) or not np.isfinite(correlation_matrix).all():
            self.logger.error("Missing or invalid market correlations")
            return {}
        # Exclude the diagonal. A single market has no other market to average.
        others = np.abs(correlation_matrix[~np.eye(n, dtype=bool)]).reshape(n, n - 1)
        penalties = 1 - 0.5 * np.minimum(1, others.mean(axis=1))
        return {
            market_id: float(fraction * penalty)
            for (market_id, fraction), penalty in zip(kelly_fractions.items(), penalties)
        }

    def _multi_objective_optimization(
        self,
        opportunities: List[MarketOpportunity],
        kelly_fractions: Dict[str, float],
        correlation_matrix: np.ndarray
    ) -> Dict[str, float]:
        """
        Multi-objective optimization balancing return, risk, and diversification.
        
        Objective function combines:
        1. Expected return (maximize)
        2. Portfolio volatility (minimize)  
        3. Maximum drawdown (minimize)
        4. Diversification ratio (maximize)
        5. Sharpe ratio (maximize)
        """
        try:
            n = len(opportunities)
            if n == 0:
                return {}
            
            limits = {}
            for opp in opportunities:
                limit = kelly_fractions.get(opp.market_id, 0.0)
                if not _finite(limit, opp.expected_return, opp.volatility) or limit < 0:
                    return {}
                limits[opp.market_id] = min(limit, self.max_position_fraction, MAX_PLANNED_POSITION)
            initial_weights = np.array(list(limits.values()), dtype=float)
            total = initial_weights.sum()
            if total <= 0:
                return {}
            if total > MAX_PLANNED_TOTAL:
                initial_weights *= MAX_PLANNED_TOTAL / total

            # Expected returns vector
            expected_returns = np.array([opp.expected_return for opp in opportunities])
            
            # Volatilities vector
            volatilities = np.array([opp.volatility for opp in opportunities])
            
            # Create covariance matrix from correlations and volatilities
            covariance_matrix = np.outer(volatilities, volatilities) * correlation_matrix
            
            def objective_function(weights):
                """Multi-objective function to minimize."""
                try:
                    # Ensure weights are valid
                    if np.any(weights < 0) or np.sum(weights) > 1.0001:  # Small tolerance
                        return 1e6
                    
                    # Portfolio return
                    portfolio_return = np.dot(weights, expected_returns)
                    
                    # Portfolio volatility
                    portfolio_vol = np.sqrt(np.dot(weights, np.dot(covariance_matrix, weights)))
                    
                    # Diversification ratio (higher is better)
                    weighted_vol = np.dot(weights, volatilities)
                    diversification_ratio = weighted_vol / (portfolio_vol + 1e-8)
                    
                    # Sharpe ratio approximation
                    sharpe = (portfolio_return / (portfolio_vol + 1e-8))
                    
                    # Maximum drawdown approximation
                    max_dd = self._estimate_portfolio_max_drawdown(weights, opportunities)
                    
                    # Multi-objective score (higher is better, so we minimize negative)
                    score = -(
                        10.0 * portfolio_return +
                        2.0 * sharpe +
                        0.5 * diversification_ratio -
                        0.2 * portfolio_vol -
                        0.1 * max_dd
                    )
                    
                    return score
                    
                except Exception as e:
                    return 1e6  # Large penalty for errors
            
            # A minimum portfolio weight would force spending on thin forecasts.
            try:
                result = minimize(
                    objective_function,
                    initial_weights,
                    method='SLSQP',
                    bounds=[(0, limit) for limit in limits.values()],
                    constraints=[{'type': 'ineq', 'fun': lambda w: MAX_PLANNED_TOTAL - np.sum(w)}],
                    options={'maxiter': 500, 'ftol': 1e-6},
                )
            except Exception as e:
                self.logger.warning(f"Solver failed: {e}")
                return self._simple_allocation_fallback(opportunities, limits)
            if not result.success:
                self.logger.warning(f"Solver did not converge: {result.message}")
                return self._simple_allocation_fallback(opportunities, limits)

            # A successful zero solution is valid. A malformed one is unusable.
            if len(result.x) != n or any(not _finite(w) or w < 0 for w in result.x):
                return {}
            return {
                market_id: float(min(weight, limit))
                for (market_id, limit), weight in zip(limits.items(), result.x)
                if weight > 0 and limit > 0
            }
        except Exception as e:
            self.logger.error(f"Error in multi-objective optimization: {e}")
            return {}

    def _simple_allocation_fallback(
        self, opportunities: List[MarketOpportunity], limits: Dict[str, float]
    ) -> Dict[str, float]:
        """Rank at most five eligible markets within their adjusted budgets."""
        try:
            scores = []
            for opp in opportunities:
                limit = limits.get(opp.market_id, 0.0)
                score = opp.expected_return * opp.confidence * abs(opp.edge)
                if _finite(limit, score) and limit > 0 and score > 0:
                    scores.append((opp.market_id, score))
            scores.sort(key=lambda item: item[1], reverse=True)

            allocation = {}
            total = 0.0
            for rank, (market_id, _) in enumerate(scores[:5]):
                weight = min(
                    0.25 - rank * 0.03, limits[market_id], self.max_position_fraction,
                    MAX_PLANNED_TOTAL - total,
                )
                if weight <= 0:
                    break
                allocation[market_id] = weight
                total += weight

            self.logger.info(f"Simple fallback allocation: {len(allocation)} positions, {total:.1%} capital")
            return allocation
        except Exception as e:
            self.logger.error(f"Error in simple allocation fallback: {e}")
            return {}

    def _apply_risk_constraints(
        self, allocation: Dict[str, float], opportunities: List[MarketOpportunity]
    ) -> Dict[str, float]:
        """Check a proposal independently and apply the dollar floor after all caps."""
        try:
            if not (
                _finite(self.total_capital, self.min_position_size, self.max_position_fraction)
                and self.total_capital > 0 and self.min_position_size >= 0
                and 0 < self.max_position_fraction <= 1
            ):
                return {}
            limits = {opp.market_id: opp.risk_adjusted_fraction for opp in opportunities}
            if len(limits) != len(opportunities):
                return {}

            constrained = {}
            total = 0.0
            for market_id, proposed in allocation.items():
                limit = limits.get(market_id, 0.0)
                if not _finite(limit, proposed) or limit < 0 or proposed < 0:
                    return {}
                weight = min(
                    proposed, limit, self.max_position_fraction, MAX_PLANNED_POSITION,
                    MAX_PLANNED_TOTAL - total,
                )
                if weight > 0 and weight * self.total_capital >= self.min_position_size:
                    constrained[market_id] = weight
                    total += weight
            return constrained
        except Exception as e:
            self.logger.error(f"Error applying risk constraints: {e}")
            return {}

    def _calculate_portfolio_metrics(
        self,
        allocation: Dict[str, float],
        opportunities: List[MarketOpportunity],
        correlation_matrix: np.ndarray
    ) -> Dict:
        """
        Calculate comprehensive portfolio metrics.
        """
        try:
            if not allocation:
                return self._empty_portfolio_metrics()
            
            # Get vectors for allocated opportunities
            allocated_opps = [opp for opp in opportunities if opp.market_id in allocation]
            weights = np.array([allocation[opp.market_id] for opp in allocated_opps])
            returns = np.array([opp.expected_return for opp in allocated_opps])
            volatilities = np.array([opp.volatility for opp in allocated_opps])
            
            # Portfolio return
            portfolio_return = np.dot(weights, returns)
            
            # Portfolio volatility
            n = len(allocated_opps)
            if n > 1:
                # `correlation_matrix` was built over ALL `opportunities` in
                # their original order, so row/col i belongs to opportunities[i].
                # Index by each allocated market's actual position — slicing
                # [:n, :n] would pair allocated markets with whichever markets
                # happened to be first in the input, corrupting the covariance
                # (and therefore volatility/Sharpe/VaR) whenever the allocated
                # set isn't the leading n.
                index_by_id = {opp.market_id: i for i, opp in enumerate(opportunities)}
                allocated_indices = [index_by_id[opp.market_id] for opp in allocated_opps]
                if max(allocated_indices) < correlation_matrix.shape[0]:
                    allocated_corr_matrix = correlation_matrix[np.ix_(allocated_indices, allocated_indices)]
                else:
                    # Defensive: matrix smaller than expected — drop cross-terms.
                    allocated_corr_matrix = np.eye(n)
                covariance_matrix = np.outer(volatilities, volatilities) * allocated_corr_matrix
                portfolio_vol = np.sqrt(np.dot(weights, np.dot(covariance_matrix, weights)))
            else:
                portfolio_vol = volatilities[0] * weights[0] if len(volatilities) > 0 else 0.0
            
            # Sharpe ratio
            portfolio_sharpe = portfolio_return / (portfolio_vol + 1e-8)
            
            # Diversification ratio
            weighted_vol = np.dot(weights, volatilities)
            diversification_ratio = weighted_vol / (portfolio_vol + 1e-8)
            
            # Capital usage
            total_capital_used = sum(allocation.values()) * self.total_capital
            
            # Risk metrics (simplified)
            portfolio_var_95 = portfolio_vol * 1.645  # 95% VaR
            portfolio_cvar_95 = portfolio_var_95 * 1.2  # Approximate CVaR
            
            # Kelly metrics
            aggregate_kelly = sum(
                opp.kelly_fraction * allocation[opp.market_id] 
                for opp in allocated_opps
            )
            
            portfolio_growth_rate = portfolio_return - (portfolio_vol ** 2) / 2  # Geometric return approximation
            
            # Maximum drawdown
            max_portfolio_drawdown = self._estimate_portfolio_max_drawdown(weights, allocated_opps)
            
            return {
                'total_capital_used': total_capital_used,
                'expected_portfolio_return': portfolio_return,
                'portfolio_volatility': portfolio_vol,
                'portfolio_sharpe': portfolio_sharpe,
                'max_portfolio_drawdown': max_portfolio_drawdown,
                'diversification_ratio': diversification_ratio,
                'portfolio_var_95': portfolio_var_95,
                'portfolio_cvar_95': portfolio_cvar_95,
                'aggregate_kelly_fraction': aggregate_kelly,
                'portfolio_growth_rate': portfolio_growth_rate
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating portfolio metrics: {e}")
            return self._empty_portfolio_metrics()

    # Helper methods
    
    async def _detect_market_regime(self):
        """Detect current market regime for Kelly adjustments."""
        # Simplified regime detection - in production would use more sophisticated methods
        self.market_state = "normal"  # Default
    
    def _get_regime_multiplier(self) -> float:
        """Get Kelly multiplier based on market regime."""
        regime_multipliers = {
            "normal": 1.0,
            "volatile": 0.7,  # Reduce Kelly in volatile markets
            "trending": 1.2   # Increase Kelly in trending markets
        }
        return regime_multipliers.get(self.market_state, 1.0)
    
    def _calculate_sharpe_ratio(self, opp: MarketOpportunity) -> float:
        """Calculate Sharpe ratio for opportunity."""
        return opp.expected_return / (opp.volatility + 1e-8)
    
    def _calculate_sortino_ratio(self, opp: MarketOpportunity) -> float:
        """Calculate Sortino ratio (downside deviation)."""
        # Simplified - assumes normal distribution
        downside_vol = opp.volatility * 0.7  # Approximation
        return opp.expected_return / (downside_vol + 1e-8)
    
    def _estimate_max_drawdown_contribution(self, opp: MarketOpportunity) -> float:
        """Estimate maximum drawdown contribution."""
        # Simplified approximation
        return opp.volatility * 2.0
    
    async def _get_category_correlation(self, market_id1: str, market_id2: str) -> float:
        """Get correlation based on market categories."""
        # Simplified - would query market metadata
        return 0.1  # Default low correlation
    
    async def _get_content_similarity(self, opp1: MarketOpportunity, opp2: MarketOpportunity) -> float:
        """Get content similarity using AI."""
        # Simplified - would use embeddings or AI analysis
        return 0.1  # Default low similarity
    
    def _ensure_positive_semidefinite(self, matrix: np.ndarray) -> np.ndarray:
        """Ensure correlation matrix is positive semidefinite."""
        try:
            eigenvals, eigenvecs = np.linalg.eigh(matrix)
            eigenvals = np.maximum(eigenvals, 0.001)  # Ensure positive
            return eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
        except Exception:
            return np.eye(matrix.shape[0])
    
    def _estimate_portfolio_max_drawdown(self, weights: np.ndarray, opportunities: List[MarketOpportunity]) -> float:
        """Estimate portfolio maximum drawdown."""
        # Simplified approximation
        individual_mdd = np.array([opp.max_drawdown_contribution for opp in opportunities])
        return np.dot(weights, individual_mdd) * 0.8  # Diversification benefit
    
    def _empty_allocation(self) -> PortfolioAllocation:
        """Return empty portfolio allocation."""
        return PortfolioAllocation(
            allocations={},
            **self._empty_portfolio_metrics()
        )
    
    def _empty_portfolio_metrics(self) -> Dict:
        """Return empty portfolio metrics."""
        return {
            'total_capital_used': 0.0,
            'expected_portfolio_return': 0.0,
            'portfolio_volatility': 0.0,
            'portfolio_sharpe': 0.0,
            'max_portfolio_drawdown': 0.0,
            'diversification_ratio': 1.0,
            'portfolio_var_95': 0.0,
            'portfolio_cvar_95': 0.0,
            'aggregate_kelly_fraction': 0.0,
            'portfolio_growth_rate': 0.0
        }

