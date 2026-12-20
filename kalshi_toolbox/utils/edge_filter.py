"""Screen candidate forecasts against the configured minimum after estimated fees.

The comparison uses a reference quote and its complement. Execution still
requires a fresh book, the actual side's ask, available size and risk checks.
"""

from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from fractions import Fraction
import math

import kalshi_toolbox.config.settings as config
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.utils.fees import taker_fee


def _is_prob(x: Any) -> bool:
    """True only for a finite real number in [0, 1]. bool/None/str are not probabilities."""
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and 0.0 <= x <= 1.0)


@dataclass
class EdgeFilterResult:
    """Result of edge filtering analysis."""
    passes_filter: bool
    edge_magnitude: float
    edge_percentage: float
    side: str  # "YES" or "NO"
    reason: str
    confidence_adjusted_edge: float
    fee_per_contract: float = 0.0
    net_edge: float = 0.0


class EdgeFilter:
    """The strictest applicable edge floor wins, irrespective of confidence."""

    MIN_EDGE_REQUIREMENT = 0.04
    HIGH_CONFIDENCE_EDGE = 0.03
    MEDIUM_CONFIDENCE_EDGE = 0.05
    LOW_CONFIDENCE_EDGE = 0.08

    # Never looser than settings (decide.py applies the same floor); max() so it can only tighten.
    MIN_CONFIDENCE_FOR_TRADE = max(0.35, settings.trading.min_confidence_to_trade)
    MAX_ACCEPTABLE_RISK = 0.6          # INCREASED: 60% max position risk (was 50%)
    
    # UPDATED: More permissive quality filters
    MIN_VOLUME_FOR_HIGH_EDGE = 500     # DECREASED: Lower volume requirement (was 2000, now 500)
    MIN_SPREAD_QUALITY = 0.03          # INCREASED: Allow wider spreads (was 0.02, now 0.03)
    
    @staticmethod
    def _rejected(reason: str) -> "EdgeFilterResult":
        return EdgeFilterResult(passes_filter=False, edge_magnitude=0.0, edge_percentage=0.0,
                                side="NONE", reason=reason, confidence_adjusted_edge=0.0)

    @classmethod
    def minimum_edge(cls, confidence: float) -> float:
        if not _is_prob(confidence):
            raise ValueError("Invalid confidence")
        if confidence >= 0.8:
            tier = cls.HIGH_CONFIDENCE_EDGE
        elif confidence >= 0.6:
            tier = cls.MEDIUM_CONFIDENCE_EDGE
        else:
            tier = cls.LOW_CONFIDENCE_EDGE
        floors = (config.min_trade_edge, cls.MIN_EDGE_REQUIREMENT, tier)
        if not all(_is_prob(floor) for floor in floors):
            raise ValueError("Invalid minimum trade edge")
        return max(floors)

    @classmethod
    def calculate_edge(
        cls,
        ai_probability: float,
        market_probability: float,
        confidence: Optional[float] = None,
        *,
        contracts: int = 1,
    ) -> EdgeFilterResult:
        """
        Calculate edge and determine if it meets filtering criteria.
        
        Args:
            ai_probability: AI predicted probability (0.0 to 1.0)
            market_probability: Current market price/probability (0.0 to 1.0)
            confidence: AI confidence level (0.0 to 1.0)
            contracts: Order size for fee estimation. Use one if size is unknown.
            
        Returns:
            EdgeFilterResult with filtering decision and details
        """
        
        # Validate inputs: fail closed on missing/invalid data, never clamp into a tradable value.
        # A TypeError for None/str probabilities is deliberate (callers rely on it).
        for name, val in (("ai_probability", ai_probability), ("market_probability", market_probability)):
            if not isinstance(val, (int, float)):
                raise TypeError(f"{name} must be a number, got {type(val).__name__}")
        if not _is_prob(ai_probability):
            return cls._rejected(f"Invalid ai_probability {ai_probability!r}: must be finite and in [0, 1]")
        if not _is_prob(market_probability) or market_probability in (0.0, 1.0):
            return cls._rejected(f"No valid market quote (price {market_probability!r}): must be finite and strictly between 0 and 1")
        if not _is_prob(confidence):
            return cls._rejected(f"Invalid confidence {confidence!r}: must be finite and in [0, 1]")
        if type(contracts) is not int or not 1 <= contracts <= 1_000_000:
            return cls._rejected("Invalid whole contract count for fee estimation")
        try:
            required_edge = cls.minimum_edge(confidence)
        except ValueError as exc:
            return cls._rejected(str(exc))
        floors = (cls.MIN_CONFIDENCE_FOR_TRADE, settings.trading.min_confidence_to_trade)
        if not all(_is_prob(floor) for floor in floors):
            return cls._rejected("Invalid minimum confidence")
        required_confidence = max(floors)
        ai_probability = max(0.01, min(0.99, ai_probability))  # in-range AI 0/1 is only softened to 1%/99%

        # Preserve gross fields for callers. Compare the estimated net amount
        # in whole-order units so dividing a rounded fee cannot shift a cutoff.
        signed = Fraction(str(ai_probability)) - Fraction(str(market_probability))
        fee = Fraction(str(taker_fee(contracts, market_probability)))
        net_order = abs(signed) * contracts - fee
        net_edge = float(net_order / contracts)
        edge_magnitude = float(signed)
        edge_percentage = abs(edge_magnitude)
        
        # Determine position side based on edge direction
        if edge_magnitude > 0:
            side = "YES"  # AI thinks YES is underpriced
        else:
            side = "NO"   # AI thinks NO is underpriced (YES is overpriced)
        
        confidence_adjusted_edge = edge_percentage * confidence
        if confidence < required_confidence:
            passes_filter = False
            reason = f"Confidence {confidence:.1%} below minimum {required_confidence:.1%}"
        elif net_order < Fraction(str(required_edge)) * contracts:
            passes_filter = False
            reason = f"Edge after estimated fee {net_edge:.3%} below required {required_edge:.1%}"
        else:
            passes_filter = True
            reason = f"Meets requirements with {net_edge:.3%} after estimated fee, {confidence:.1%} confidence"
        
        return EdgeFilterResult(
            passes_filter=passes_filter,
            edge_magnitude=edge_magnitude,
            edge_percentage=edge_percentage,
            side=side,
            reason=reason,
            confidence_adjusted_edge=confidence_adjusted_edge,
            fee_per_contract=float(fee / contracts),
            net_edge=net_edge,
        )
    
    @classmethod
    def filter_opportunities(
        cls,
        opportunities: List[Dict[str, Any]],
        require_edge_filter: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Filter a list of market opportunities based on edge requirements.
        
        Args:
            opportunities: List of opportunity dictionaries with edge, confidence, etc.
            require_edge_filter: Whether to apply edge filtering (default True)
            
        Returns:
            Filtered list of opportunities that meet edge requirements
        """
        if not require_edge_filter:
            return opportunities
        
        filtered_opportunities = []
        
        for opp in opportunities:
            # Extract required fields
            if "predicted_probability" not in opp or "market_probability" not in opp:
                continue
            ai_prob = opp["predicted_probability"]
            market_prob = opp["market_probability"]
            confidence = opp.get("confidence")
            
            # Calculate edge
            edge_result = cls.calculate_edge(ai_prob, market_prob, confidence)
            
            # Add to filtered list if it passes
            if edge_result.passes_filter:
                # Add edge analysis to opportunity
                opp['edge_filter_result'] = edge_result
                opp['filtered_edge'] = edge_result.edge_magnitude
                opp['edge_percentage'] = edge_result.edge_percentage
                opp['net_edge'] = edge_result.net_edge
                opp['recommended_side'] = edge_result.side
                
                filtered_opportunities.append(opp)
        
        return filtered_opportunities
    
    @classmethod
    def should_trade_market(
        cls,
        ai_probability: float,
        market_probability: float,
        confidence: float,
        additional_filters: Optional[Dict[str, Any]] = None
    ) -> tuple[bool, str, EdgeFilterResult]:
        """
        Comprehensive trading decision based on edge filtering.
        
        Args:
            ai_probability: AI predicted probability
            market_probability: Market price/probability  
            confidence: AI confidence level
            additional_filters: Optional additional filtering criteria
            
        Returns:
            (should_trade, reason, edge_result)
        """
        
        # Calculate edge
        edge_result = cls.calculate_edge(ai_probability, market_probability, confidence)
        
        # Basic edge filter
        if not edge_result.passes_filter:
            return False, edge_result.reason, edge_result
        
        # Additional filters if provided
        if additional_filters:
            volume = additional_filters.get('volume', 0)
            min_volume = additional_filters.get('min_volume', 1000)
            
            if not (math.isfinite(volume) and math.isfinite(min_volume) and volume >= min_volume >= 0):
                return False, f"Volume {volume} below minimum {min_volume}", edge_result
            
            time_to_expiry = additional_filters.get('time_to_expiry_days', 30)
            max_time = additional_filters.get('max_time_to_expiry', 365)
            
            if not (math.isfinite(time_to_expiry) and time_to_expiry > 0):
                return False, f"Time to expiry {time_to_expiry} days is not a valid future horizon", edge_result
            if not math.isfinite(max_time) or time_to_expiry > max_time:
                return False, f"Time to expiry {time_to_expiry} days exceeds maximum {max_time}", edge_result
        
        return True, f"TRADE APPROVED: {edge_result.reason}", edge_result
    
    @classmethod
    def get_edge_summary(cls, edge_results: List[EdgeFilterResult]) -> Dict[str, Any]:
        """
        Generate summary statistics for a list of edge filtering results.
        
        Returns:
            Dictionary with summary statistics
        """
        total = len(edge_results)
        passed = sum(1 for r in edge_results if r.passes_filter)
        denominator = total or 1
        pass_rate = passed / denominator

        avg_edge = sum(r.edge_percentage for r in edge_results) / denominator
        avg_confidence_adj = sum(r.confidence_adjusted_edge for r in edge_results) / denominator
        
        yes_positions = sum(1 for r in edge_results if r.side == "YES")
        no_positions = sum(1 for r in edge_results if r.side == "NO")
        
        return {
            "total_opportunities": total,
            "passed_filter": passed,
            "filtered_out": total - passed,
            "pass_rate": pass_rate,
            "average_edge": avg_edge,
            "average_net_edge": sum(r.net_edge for r in edge_results) / denominator,
            "average_confidence_adjusted_edge": avg_confidence_adj,
            "yes_positions": yes_positions,
            "no_positions": no_positions,
            "side_balance": yes_positions / total if total > 0 else 0.0
        }


# Convenience functions for backward compatibility
def calculate_edge(ai_prob: float, market_prob: float, confidence: float = 0.7) -> EdgeFilterResult:
    """Convenience function for edge calculation."""
    return EdgeFilter.calculate_edge(ai_prob, market_prob, confidence)


def passes_edge_filter(ai_prob: float, market_prob: float, confidence: float = 0.7) -> bool:
    """Simple boolean check for edge filtering."""
    result = EdgeFilter.calculate_edge(ai_prob, market_prob, confidence)
    return result.passes_filter


def get_minimum_edge_for_confidence(confidence: float) -> float:
    """Get the minimum edge required for a given confidence level."""
    return EdgeFilter.minimum_edge(confidence)
