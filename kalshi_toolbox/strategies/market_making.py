"""Experimental paired limit order example.

Quotes can remain open, fill on one side only or lose money. The optional
monitor flags local records for review. It does not manage resting orders
or establish that exchange state matches the in-memory counters.
"""

import math
from datetime import datetime
from decimal import Decimal
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import numpy as np

from kalshi_toolbox.clients.kalshi_client import KalshiClient
from kalshi_toolbox.clients.xai_client import XAIClient
from kalshi_toolbox.utils.database import DatabaseManager, Market
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.config.trading_mode import entry_mode
from kalshi_toolbox.utils.logging_setup import get_trading_logger

# Capital base for market-making sizing (USD). Fixed because no equity value
# reaches the sizing function. Do not raise without a portfolio-based source.
MARKET_MAKING_CAPITAL_CAP = 1000


@dataclass
class LimitOrder:
    """Represents a limit order in the market making strategy."""
    market_id: str
    side: str  # "YES" or "NO"
    price: float  # Limit price in cents
    quantity: int
    order_type: str = "limit"
    status: str = "pending"  # pending, placed, filled, cancelled
    order_id: Optional[str] = None
    placed_at: Optional[datetime] = None
    expected_profit: float = 0.0
    review_required: bool = False
    
    
@dataclass
class MarketMakingOpportunity:
    """Represents a market making opportunity with calculated spreads."""
    market_id: str
    market_title: str
    current_yes_price: float
    current_no_price: float
    ai_predicted_prob: float
    ai_confidence: float
    
    # Calculated optimal prices
    optimal_yes_bid: float
    optimal_yes_ask: float
    optimal_no_bid: float
    optimal_no_ask: float
    
    # Expected profits
    yes_spread_profit: float
    no_spread_profit: float
    total_expected_profit: float
    
    # Risk metrics
    inventory_risk: float
    volatility_estimate: float
    
    # Order sizing
    optimal_yes_size: int
    optimal_no_size: int


class AdvancedMarketMaker:
    """
    Advanced market making strategy that provides liquidity while capturing edge.
    
    This implements cutting-edge market making techniques:
    - Dynamic spread calculation based on volatility and edge
    - Inventory risk management  
    - Optimal order sizing using Kelly Criterion
    - Cross-market arbitrage opportunities
    """
    
    def __init__(
        self,
        db_manager: DatabaseManager,
        kalshi_client: KalshiClient,
        xai_client: XAIClient
    ):
        self.db_manager = db_manager
        self.kalshi_client = kalshi_client
        self.xai_client = xai_client
        self.logger = get_trading_logger("market_maker")
        
        # Market making parameters
        self.min_spread = getattr(settings.trading, 'min_spread_for_making', 0.03)  # $0.03 minimum
        self.max_spread = getattr(settings.trading, 'max_bid_ask_spread', 0.10)  # $0.10 maximum
        self.target_inventory = 0.0  # Neutral inventory target
        self.inventory_penalty = getattr(settings.trading, 'max_inventory_risk', 0.01)
        self.volatility_multiplier = 2.0  # Volatility adjustment factor
        
        # Order management
        self.active_orders: Dict[str, List[LimitOrder]] = {}  # market_id -> orders
        self.filled_orders: List[LimitOrder] = []
        self.total_pnl = 0.0
        
        # Performance tracking
        self.markets_traded = 0
        self.total_volume = 0
        self.win_rate = 0.0

    async def analyze_market_making_opportunities(
        self, 
        markets: List[Market]
    ) -> List[MarketMakingOpportunity]:
        """
        Analyze markets for market making opportunities.
        
        Returns list of opportunities ranked by expected profitability.
        """
        opportunities = []
        
        for market in markets:
            try:
                # Get current market data
                market_data = await self.kalshi_client.get_market(market.market_id)
                if not market_data:
                    continue
                    
                # Handle both new and old field formats
                current_yes_price = float(market_data.get('yes_bid_dollars', 0) or market_data.get('yes_price', 0) or 0)
                current_no_price = float(market_data.get('no_bid_dollars', 0) or market_data.get('no_price', 0) or 0)
                
                # Convert cents to dollars if needed
                if current_yes_price > 1.0:
                    current_yes_price = current_yes_price / 100.0
                if current_no_price > 1.0:
                    current_no_price = current_no_price / 100.0
                
                # NaN slips past the range check below, and a NaN bid clamps up to 0.99.
                if not all(math.isfinite(x) and x >= 0 for x in (current_yes_price, current_no_price)):
                    self.logger.warning(f"Unusable prices for {market.market_id}, skipping")
                    continue

                if market_data.get('status') not in ('active', 'open'):
                    self.logger.info(f"Skipping {market.market_id} - market status {market_data.get('status')}")
                    continue

                # Same-side asks (dollars) cap our bids; 0 = no ask on that side
                yes_ask = self._book_ask(market_data, 'yes_ask_dollars', 'yes_ask')
                no_ask = self._book_ask(market_data, 'no_ask_dollars', 'no_ask')

                # Skip if prices are extreme (hard to make markets) - relaxed thresholds
                if current_yes_price < 0.02 or current_yes_price > 0.98:
                    continue
                
                # Get AI prediction for edge calculation
                analysis = await self._get_ai_analysis(market)
                if not analysis:
                    continue
                    
                ai_prob = analysis.get('probability', 0.5)
                ai_confidence = analysis.get('confidence', 0.5)
                
                # Apply edge filtering before creating market making opportunity
                from kalshi_toolbox.utils.edge_filter import EdgeFilter
                
                # Check if either side meets edge requirements
                yes_edge_result = EdgeFilter.calculate_edge(ai_prob, current_yes_price, ai_confidence)
                no_edge_result = EdgeFilter.calculate_edge(1 - ai_prob, current_no_price, ai_confidence)
                
                # Only proceed if at least one side meets edge requirements
                if yes_edge_result.passes_filter or no_edge_result.passes_filter:
                    # Calculate market making opportunity
                    opportunity = await self._calculate_market_making_opportunity(
                        market, current_yes_price, current_no_price, ai_prob, ai_confidence,
                        yes_ask, no_ask
                    )
                    
                    if opportunity and opportunity.total_expected_profit > 0:
                        opportunities.append(opportunity)
                        self.logger.info(f"✅ MARKET MAKING APPROVED: {market.market_id} - YES edge: {yes_edge_result.edge_percentage:.1%}, NO edge: {no_edge_result.edge_percentage:.1%}")
                else:
                    self.logger.info(f"❌ MARKET MAKING FILTERED: {market.market_id} - Insufficient edge on both sides")
                    
            except Exception as e:
                self.logger.error(f"Error analyzing market {market.market_id}: {e}")
                continue
        
        # Sort by expected profitability
        opportunities.sort(key=lambda x: x.total_expected_profit, reverse=True)
        return opportunities

    @staticmethod
    def _book_ask(market_data: Dict, dollars_key: str, cents_key: str) -> float:
        """Best ask in dollars; the key that supplied it fixes the unit. 0.0 when the side has none."""
        dollars = float(market_data.get(dollars_key, 0) or 0)
        if dollars:
            return dollars
        return float(market_data.get(cents_key, 0) or 0) / 100.0

    async def _calculate_market_making_opportunity(
        self,
        market: Market,
        yes_price: float,
        no_price: float, 
        ai_prob: float,
        ai_confidence: float,
        yes_ask: float = 0.0,
        no_ask: float = 0.0
    ) -> Optional[MarketMakingOpportunity]:
        """
        Calculate optimal market making prices and expected profits.
        """
        try:
            # Calculate edge (difference between AI prediction and market price)
            yes_edge = ai_prob - yes_price
            no_edge = (1 - ai_prob) - no_price
            
            # Estimate volatility from price and time to expiry
            volatility = self._estimate_volatility(yes_price, market)
            
            # Calculate optimal spreads
            base_spread = max(self.min_spread, min(self.max_spread, volatility * self.volatility_multiplier))
            
            # Adjust spread based on edge and confidence
            edge_adjustment = abs(yes_edge) * ai_confidence
            adjusted_spread = base_spread * (1 + edge_adjustment)
            
            # Calculate optimal bid/ask prices
            if yes_edge > 0:  # AI thinks YES is underpriced
                optimal_yes_bid = yes_price + (adjusted_spread / 2)
                optimal_yes_ask = yes_price + adjusted_spread
                optimal_no_bid = no_price - adjusted_spread
                optimal_no_ask = no_price - (adjusted_spread / 2)
            else:  # AI thinks NO is underpriced  
                optimal_yes_bid = yes_price - adjusted_spread
                optimal_yes_ask = yes_price - (adjusted_spread / 2)
                optimal_no_bid = no_price + (adjusted_spread / 2)
                optimal_no_ask = no_price + adjusted_spread
            
            # Ensure prices are within bounds
            optimal_yes_bid = max(0.01, min(0.99, optimal_yes_bid))
            optimal_yes_ask = max(0.01, min(0.99, optimal_yes_ask))
            optimal_no_bid = max(0.01, min(0.99, optimal_no_bid))
            optimal_no_ask = max(0.01, min(0.99, optimal_no_ask))

            # A bid at or above the same-side ask fills at once as a taker: keep each bid
            # one cent under its ask, and quote no side whose ask is missing or <= 1c
            yes_quotable = yes_ask > 0.01
            no_quotable = no_ask > 0.01
            if yes_quotable:
                optimal_yes_bid = max(0.01, min(optimal_yes_bid, yes_ask - 0.01))
            if no_quotable:
                optimal_no_bid = max(0.01, min(optimal_no_bid, no_ask - 0.01))
            
            # Calculate expected profits
            yes_spread_profit = (optimal_yes_ask - optimal_yes_bid) * ai_confidence
            no_spread_profit = (optimal_no_ask - optimal_no_bid) * ai_confidence
            total_expected_profit = yes_spread_profit + no_spread_profit
            
            # Calculate optimal position sizes using Kelly Criterion
            yes_size, no_size = self._calculate_optimal_sizes(
                yes_edge, no_edge, volatility, ai_confidence
            )
            yes_size = yes_size if yes_quotable else 0
            no_size = no_size if no_quotable else 0
            
            return MarketMakingOpportunity(
                market_id=market.market_id,
                market_title=market.title,
                current_yes_price=yes_price,
                current_no_price=no_price,
                ai_predicted_prob=ai_prob,
                ai_confidence=ai_confidence,
                optimal_yes_bid=optimal_yes_bid,
                optimal_yes_ask=optimal_yes_ask,
                optimal_no_bid=optimal_no_bid,
                optimal_no_ask=optimal_no_ask,
                yes_spread_profit=yes_spread_profit,
                no_spread_profit=no_spread_profit,
                total_expected_profit=total_expected_profit,
                inventory_risk=volatility,
                volatility_estimate=volatility,
                optimal_yes_size=yes_size,
                optimal_no_size=no_size
            )
            
        except Exception as e:
            self.logger.error(f"Error calculating opportunity for {market.market_id}: {e}")
            return None

    def _estimate_volatility(self, price: float, market: Market) -> float:
        """
        Estimate market volatility based on price level and time to expiry.
        
        Uses the theoretical volatility of binary options.
        """
        try:
            # Get time to expiry in days
            if hasattr(market, 'expiration_ts') and market.expiration_ts:
                expiry_time = datetime.fromtimestamp(market.expiration_ts)
                time_to_expiry = (expiry_time - datetime.now()).total_seconds() / 86400
                time_to_expiry = max(0.1, time_to_expiry)  # Minimum 0.1 days
            else:
                time_to_expiry = 7.0  # Default 7 days
            
            # Binary option volatility formula: σ = sqrt(p(1-p)/t)
            # Where p is probability and t is time to expiry
            intrinsic_vol = np.sqrt(price * (1 - price) / time_to_expiry)
            
            # Scale to reasonable range
            return max(0.01, min(0.20, intrinsic_vol))
            
        except Exception as e:
            self.logger.error(f"Error estimating volatility: {e}")
            return 0.05  # Default 5%

    def _calculate_optimal_sizes(
        self, 
        yes_edge: float, 
        no_edge: float, 
        volatility: float,
        confidence: float
    ) -> Tuple[int, int]:
        """
        Calculate position sizes from quoting edge.

        NOTE: despite the comments below, this is NOT the Kelly criterion —
        it is a linear edge scaler (win_prob - 0.5) / 0.5 capped at 25%.
        The canonical Kelly kernel lives in kalshi_toolbox/utils/position_sizing.py;
        if this sizing is ever revisited, use that instead of "fixing" the
        formula here in place.
        """
        try:
            # Available capital for market making. No equity/portfolio value is
            # in scope here, so use the fixed cap. settings.trading has no
            # `max_position_size`; the getattr fallback was always taken.
            available_capital = MARKET_MAKING_CAPITAL_CAP
            
            # Kelly fraction calculation
            # f* = (bp - q) / b where b=odds, p=win_prob, q=lose_prob
            
            # For YES side
            if yes_edge > 0:
                win_prob = 0.5 + (yes_edge * confidence)
                kelly_yes = max(0, min(0.25, (win_prob - 0.5) / 0.5))  # Cap at 25%
                yes_size = int(available_capital * kelly_yes)
            else:
                yes_size = int(available_capital * 0.05)  # Small size for unfavorable
            
            # For NO side  
            if no_edge > 0:
                win_prob = 0.5 + (no_edge * confidence)
                kelly_no = max(0, min(0.25, (win_prob - 0.5) / 0.5))
                no_size = int(available_capital * kelly_no)
            else:
                no_size = int(available_capital * 0.05)
            
            # Ensure minimum sizes
            yes_size = max(10, yes_size)  # Minimum $10
            no_size = max(10, no_size)
            
            return yes_size, no_size
            
        except Exception as e:
            self.logger.error(f"Error calculating sizes: {e}")
            return 50, 50  # Default sizes

    async def execute_market_making_strategy(
        self, 
        opportunities: List[MarketMakingOpportunity],
        capital: Optional[float] = None
    ) -> Dict:
        """
        Execute market making strategy on top opportunities.

        ``capital`` is the dollar allotment for the whole call; it is split evenly
        across the opportunities and each market's YES+NO bids are scaled down to
        fit. None keeps the legacy unscaled sizes.
        """
        results = {
            'orders_placed': 0,
            'total_exposure': 0.0,
            'expected_profit': 0.0,
            'markets_count': 0
        }
        
        # Limit to top opportunities based on available capital
        max_markets = getattr(settings.trading, 'max_concurrent_markets', 10)
        top_opportunities = opportunities[:max_markets]
        
        # NaN compares false against the cost check, which would skip scaling altogether.
        if capital is not None and not math.isfinite(capital):
            self.logger.warning(f"Market making capital is {capital}, placing nothing")
            return results

        budget = capital / len(top_opportunities) if capital is not None and top_opportunities else None
        for opportunity in top_opportunities:
            try:
                orders = await self._place_market_making_orders(opportunity, budget)
                
                # Count only orders the exchange accepted (a refused order is "failed").
                placed = [o for o in orders if o.status == "placed"]
                if not placed:
                    self.logger.warning(f"No market making orders placed for {opportunity.market_id}")
                    continue
                results['orders_placed'] += len(placed)
                results['total_exposure'] += sum(o.quantity * o.price / 100.0 for o in placed)
                results['expected_profit'] += sum(o.expected_profit for o in placed)
                results['markets_count'] += 1
                
                self.logger.info(
                    f"Market making orders placed for {opportunity.market_title}: "
                    f"Expected profit: ${opportunity.total_expected_profit:.2f}"
                )
                
            except Exception as e:
                self.logger.error(f"Error executing market making for {opportunity.market_id}: {e}")
                continue
        
        return results

    async def _place_market_making_orders(
        self, opportunity: MarketMakingOpportunity, budget: Optional[float] = None
    ) -> List[LimitOrder]:
        """
        Place the actual limit orders for market making; returns the orders (check .status).

        ``budget`` caps the combined dollar cost of the YES and NO bids.
        """
        orders = []
        yes_qty, no_qty = opportunity.optimal_yes_size, opportunity.optimal_no_size
        if budget is not None:
            cost = yes_qty * opportunity.optimal_yes_bid + no_qty * opportunity.optimal_no_bid
            if cost > budget:
                scale = budget / cost
                yes_qty, no_qty = int(yes_qty * scale), int(no_qty * scale)
        
        # Create YES bid order (we buy YES at lower price)
        yes_bid_order = LimitOrder(
            market_id=opportunity.market_id,
            side="YES",
            price=opportunity.optimal_yes_bid * 100,  # Convert to cents
            quantity=yes_qty,
            expected_profit=opportunity.yes_spread_profit
        )
        
        # Create NO bid order (we buy NO at lower price)  
        no_bid_order = LimitOrder(
            market_id=opportunity.market_id,
            side="NO", 
            price=opportunity.optimal_no_bid * 100,
            quantity=no_qty,
            expected_profit=opportunity.no_spread_profit
        )
        
        orders.extend(o for o in (yes_bid_order, no_bid_order) if o.quantity >= 1)
        
        # Place orders with Kalshi (simulated for now)
        for order in orders:
            await self._place_limit_order(order)
        
        # Track active orders
        if opportunity.market_id not in self.active_orders:
            self.active_orders[opportunity.market_id] = []
        self.active_orders[opportunity.market_id].extend(orders)
        return orders

    async def _place_limit_order(self, order: LimitOrder):
        """
        Place a limit order with the exchange.
        """
        try:
            # Check if we're in live mode
            live_mode = entry_mode()
            if type(live_mode) is not bool:
                raise ValueError("Invalid trade mode")
            
            if live_mode:
                # Place actual limit order with Kalshi
                import uuid
                client_order_id = str(uuid.uuid4())
                
                # Convert side to match Kalshi API
                side = order.side.lower()  # "YES" -> "yes", "NO" -> "no"
                
                # Set price parameters based on side
                order_params = {
                    "ticker": order.market_id,
                    "client_order_id": client_order_id,
                    "side": side,
                    "action": "buy",  # Market making involves buying at our bid prices
                    "count": order.quantity,
                    "type_": "limit"
                }
                
                # Add the appropriate price parameter
                if side == "yes":
                    # BUY bids floor (never round up into the ask); 1e-6 absorbs float error (0.58*100)
                    order_params["yes_price"] = int(math.floor(order.price + 1e-6))  # Price in cents
                else:
                    order_params["no_price"] = int(math.floor(order.price + 1e-6))
                
                # Place the order
                response = await self.kalshi_client.place_order(**order_params)
                
                if response and 'order' in response:
                    order.status = "placed"
                    order.placed_at = datetime.now()
                    order.order_id = response['order'].get('order_id', client_order_id)
                    
                    # Convert cents back to dollars for display
                    display_price = order.price / 100 if order.price > 1.0 else order.price
                    self.logger.info(
                        f"✅ LIVE limit order placed: {order.side} {order.quantity} at ${display_price:.2f} "
                        f"for market {order.market_id} (Order ID: {order.order_id})"
                    )
                else:
                    self.logger.error(f"Failed to place live order: {response}")
                    order.status = "failed"
            else:
                # Simulate order placement for paper trading
                order.status = "placed"
                order.placed_at = datetime.now()
                order.order_id = f"sim_{order.market_id}_{order.side}_{int(datetime.now().timestamp())}"
                
                self.logger.info(
                    f"📝 SIMULATED limit order placed: {order.side} {order.quantity} at {order.price:.1f}¢ "
                    f"for market {order.market_id}"
                )
            
        except Exception as e:
            self.logger.error(f"Error placing limit order: {e}")
            order.status = "failed"

    async def _get_ai_analysis(self, market: Market) -> Optional[Dict]:
        """
        Get AI analysis for market making edge calculation.
        """
        try:
            # Use existing AI analysis but optimized for market making
            prompt = f"""
            MARKET MAKING ANALYSIS REQUEST
            
            Market: {market.title}
            
            Provide a quick assessment for market making in JSON format:
            {{
                "probability": [0.0-1.0 probability estimate],
                "confidence": [0.0-1.0 confidence level],
                "volatility_factors": "brief description",
                "stability": [0.0-1.0 price stability estimate]
            }}
            
            Focus on: probability estimate and confidence in that estimate.
            """
            
            # Use AI analysis for market making - higher tokens for reasoning models
            response = await self.xai_client.get_completion(
                prompt, 
                max_tokens=3000,  # Higher for reasoning models
                temperature=0.1   # Lower for consistency
            )
            
            # Check if AI response is None (API exhausted or failed)
            if response is None:
                self.logger.info(f"AI analysis unavailable for {market.market_id} due to API limits, using conservative defaults")
                return {
                    'probability': 0.5,  # Neutral probability
                    'confidence': 0.2,   # Low confidence
                    'volatility_factors': "API unavailable",
                    'stability': 0.3     # Low stability estimate
                }
            
            # Try to parse JSON response
            try:
                import json
                import re
                
                # Try to extract JSON from the response
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                    parsed_response = json.loads(json_str)
                    
                    if isinstance(parsed_response, dict) and 'probability' in parsed_response:
                        # Validate the response
                        probability = parsed_response.get('probability')
                        confidence = parsed_response.get('confidence')
                        
                        # bool is an int in Python: a JSON true must not read as probability 1.0.
                        if (isinstance(probability, (int, float)) and not isinstance(probability, bool)
                                and 0 <= probability <= 1
                                and isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
                                and 0 <= confidence <= 1):
                            return parsed_response
                        else:
                            self.logger.warning(f"Invalid AI response format for {market.market_id}")
                    
            except (json.JSONDecodeError, ValueError) as e:
                self.logger.warning(f"Failed to parse AI response for {market.market_id}: {e}")
            
            # If AI analysis fails, provide conservative defaults
            self.logger.warning(f"AI analysis failed for {market.market_id}, using conservative defaults")
            return {
                'probability': 0.5,  # Neutral probability
                'confidence': 0.3,   # Low confidence (will result in small positions)
                'volatility_factors': 'AI analysis failed',
                'stability': 0.5
            }
                
        except Exception as e:
            self.logger.error(f"Error getting AI analysis: {e}")
            # Return conservative defaults instead of None
            return {
                'probability': 0.5,
                'confidence': 0.3,
                'volatility_factors': 'Error in analysis',
                'stability': 0.5
            }

    async def monitor_and_update_orders(self):
        """Flag local orders for review. Never submit, replace or cancel from this loop."""
        for orders in self.active_orders.values():
            for order in orders:
                if order.status != "placed":
                    continue
                try:
                    if await self._should_update_order(order):
                        await self._update_order(order)
                except Exception:
                    order.review_required = True
                    self.logger.error("Order monitoring failed. Review required.")

    async def _should_update_order(self, order: LimitOrder) -> bool:
        """Compare the last trade on the order side. A bad read cannot clear a review."""
        from kalshi_toolbox.utils.balances import fixed_amount

        try:
            data = await self.kalshi_client.get_market(order.market_id)
            market = data.get("market", data)
            if (
                market.get("ticker", order.market_id) != order.market_id
                or market.get("status", "active") not in ("active", "open")
                or order.side not in ("YES", "NO")
            ):
                raise ValueError("Cannot verify quote identity")

            prices = set()
            if "last_price_dollars" in market:
                prices.add(fixed_amount(str(market["last_price_dollars"])) * 100)
            if "yes_price" in market:
                cents = market["yes_price"]
                if type(cents) is not int:
                    raise ValueError("Invalid legacy cents")
                prices.add(Decimal(cents))
            if len(prices) != 1:
                raise ValueError("Ambiguous last trade")
            last = prices.pop()
            limit = Decimal(str(order.price))
            if not (0 < last < 100 and 0 < limit < 100):
                raise ValueError("Out-of-range price")
            side_price = last if order.side == "YES" else 100 - last
            return abs(side_price - limit) > 5
        except Exception:
            order.review_required = True
            self.logger.warning("Order price unavailable. Review required.")
            return False

    async def _update_order(self, order: LimitOrder):
        """A price move cannot prove an exchange cancellation or release a commitment."""
        if order.status == "placed":
            order.review_required = True

    def get_performance_summary(self) -> Dict:
        """
        Get performance summary of market making strategy.
        """
        try:
            orders = [order for group in self.active_orders.values() for order in group]
            active_count = sum(order.status == "placed" for order in orders)
            filled_count = len(self.filled_orders)
            
            return {
                'total_pnl': self.total_pnl,
                'active_orders': active_count,
                'review_required_orders': sum(order.review_required for order in orders),
                'filled_orders': filled_count,
                'markets_traded': self.markets_traded,
                'win_rate': self.win_rate,
                'total_volume': self.total_volume
            }
            
        except Exception:
            self.logger.error("Order summary unavailable.")
            return {}


async def run_market_making_strategy(
    db_manager: DatabaseManager,
    kalshi_client: KalshiClient,
    xai_client: XAIClient
) -> Dict:
    """
    Main entry point for market making strategy.
    """
    logger = get_trading_logger("market_making_main")
    
    try:
        # Initialize market maker
        market_maker = AdvancedMarketMaker(db_manager, kalshi_client, xai_client)
        
        # Get eligible markets (remove time restrictions!)
        markets = await db_manager.get_eligible_markets(
            volume_min=30000,  # Higher volume for market making (needs more liquidity)
            max_days_to_expiry=365  # Accept any timeline
        )
        
        if not markets:
            logger.warning("No eligible markets found for market making")
            return {'error': 'No markets available'}
        
        logger.info(f"Analyzing {len(markets)} markets for market making opportunities")
        
        # Analyze opportunities
        opportunities = await market_maker.analyze_market_making_opportunities(markets)
        
        if not opportunities:
            logger.warning("No profitable market making opportunities found")
            return {'opportunities': 0}
        
        logger.info(f"Found {len(opportunities)} profitable market making opportunities")
        
        # Execute strategy
        results = await market_maker.execute_market_making_strategy(opportunities)
        
        # Add performance summary
        results['performance'] = market_maker.get_performance_summary()
        
        logger.info(f"Market making strategy completed: {results}")
        return results
        
    except Exception as e:
        logger.error(f"Error in market making strategy: {e}")
        return {'error': str(e)}
