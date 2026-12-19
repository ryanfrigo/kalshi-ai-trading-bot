"""
Stop-Loss Calculator Module

Stop-loss and take-profit level calculation.
Provides consistent stop-loss calculation across all trading strategies.

Key Features:
- Base stop of 5–10% before volatility adjustment
- Volatility-adjusted target of 5–15% before price rounding
- Take-profit targets to lock in gains
- Time-based exit strategies
"""

from typing import Dict, Optional
from datetime import datetime, timedelta
import math


def _require_finite(**values) -> None:
    """Raise ValueError if any named value is NaN or +/-inf.

    A non-finite price makes every ordered comparison False (or clamps to a
    usable-looking number), so a stop check on corrupt data would silently
    fail open. None still raises TypeError from math.isfinite.
    """
    for name, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")


class StopLossCalculator:
    """
    Centralized stop-loss calculation.
    
    Calculate planned thresholds. A threshold cannot guarantee a fill or
    bound loss in a thin or discontinuous market.
    """
    
    # Default parameters
    MIN_STOP_LOSS_PCT = 0.05    # 5% minimum stop-loss
    MAX_STOP_LOSS_PCT = 0.10    # 10% maximum stop-loss  
    DEFAULT_STOP_LOSS_PCT = 0.07 # 7% default stop-loss
    
    # Take-profit targets
    MIN_TAKE_PROFIT_PCT = 0.15   # 15% minimum take-profit
    MAX_TAKE_PROFIT_PCT = 0.30   # 30% maximum take-profit
    DEFAULT_TAKE_PROFIT_PCT = 0.20 # 20% default take-profit
    
    @classmethod
    def calculate_stop_loss_levels(
        cls,
        entry_price: float,
        side: str,
        confidence: Optional[float] = None,
        market_volatility: Optional[float] = None,
        time_to_expiry_days: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Calculate stop-loss and take-profit levels.
        
        Args:
            entry_price: Position entry price (0.01 to 0.99)
            side: Position side ("YES" or "NO")  
            confidence: AI confidence level (0.0 to 1.0)
            market_volatility: Estimated market volatility
            time_to_expiry_days: Days until market expires
            
        Returns:
            Dictionary with stop_loss_price, take_profit_price, max_hold_hours
        """
        
        # Validate inputs
        _require_finite(entry_price=entry_price)
        entry_price = max(0.01, min(0.99, entry_price))
        # Explicit 0.0 confidence is a real (lowest) tier, not "omitted".
        confidence = 0.7 if confidence is None else confidence
        market_volatility = 0.2 if market_volatility is None else market_volatility
        time_to_expiry_days = 30.0 if time_to_expiry_days is None else time_to_expiry_days
        _require_finite(market_volatility=market_volatility, time_to_expiry_days=time_to_expiry_days)
        if market_volatility < 0:
            raise ValueError("market_volatility must be nonnegative")
        
        # Calculate stop-loss percentage based on confidence
        # Higher confidence = tighter stop-loss (more aggressive)
        # Lower confidence = wider stop-loss (more defensive)
        if confidence >= 0.8:
            stop_loss_pct = cls.MIN_STOP_LOSS_PCT  # 5% for high confidence
        elif confidence >= 0.6:
            stop_loss_pct = cls.DEFAULT_STOP_LOSS_PCT  # 7% for medium confidence  
        else:
            stop_loss_pct = cls.MAX_STOP_LOSS_PCT  # 10% for low confidence
            
        # Adjust for market volatility
        # Higher volatility = wider stops to avoid getting stopped out by noise
        volatility_adjustment = min(1.5, 1.0 + (market_volatility - 0.2))
        adjusted_stop_loss_pct = max(cls.MIN_STOP_LOSS_PCT, stop_loss_pct * volatility_adjustment)
        
        # Calculate take-profit percentage (inverse of stop-loss logic)
        # Higher confidence = wider take-profit targets
        if confidence >= 0.8:
            take_profit_pct = cls.MAX_TAKE_PROFIT_PCT  # 30% for high confidence
        elif confidence >= 0.6:
            take_profit_pct = cls.DEFAULT_TAKE_PROFIT_PCT  # 20% for medium confidence
        else:
            take_profit_pct = cls.MIN_TAKE_PROFIT_PCT  # 15% for low confidence
            
        # entry_price is the held contract's own price (the NO price for a NO
        # position), which gains when it rises, so for both sides the stop is
        # below entry and the take-profit above.
        stop_loss_price = entry_price * (1 - adjusted_stop_loss_pct)
        take_profit_price = entry_price * (1 + take_profit_pct)
            
        # Ensure prices are within valid bounds (1¢ to 99¢)
        stop_loss_price = max(0.01, min(0.99, stop_loss_price))
        take_profit_price = max(0.01, min(0.99, take_profit_price))
        
        # Calculate maximum hold time based on time to expiry
        # Hold for maximum 50% of time to expiry, or 72 hours, whichever is less
        max_hold_hours = min(72, time_to_expiry_days * 24 * 0.5)
        max_hold_hours = max(6, max_hold_hours)  # Minimum 6 hours
        
        return {
            'stop_loss_price': round(stop_loss_price, 2),
            'take_profit_price': round(take_profit_price, 2),
            'max_hold_hours': int(max_hold_hours),
            'stop_loss_pct': round(adjusted_stop_loss_pct * 100, 1),
            'take_profit_pct': round(take_profit_pct * 100, 1),
            'target_confidence_change': 0.15  # Exit if confidence drops 15%
        }
    
    @classmethod
    def calculate_simple_stop_loss(
        cls,
        entry_price: float,
        side: str,
        stop_loss_pct: float = DEFAULT_STOP_LOSS_PCT
    ) -> float:
        """
        Simple stop-loss calculation for quick use.
        
        Args:
            entry_price: Position entry price
            side: Position side ("YES" or "NO")
            stop_loss_pct: Stop-loss percentage (default 7%)
            
        Returns:
            Stop-loss price
        """
        _require_finite(entry_price=entry_price, stop_loss_pct=stop_loss_pct)
        if stop_loss_pct < 0:
            raise ValueError(
                f"stop_loss_pct must be >= 0 (a negative pct puts the stop above entry), got {stop_loss_pct!r}"
            )
        # Held-contract price for both sides: the stop sits below entry.
        stop_loss_price = entry_price * (1 - stop_loss_pct)
        return max(0.01, min(0.99, round(stop_loss_price, 2)))
    
    @classmethod
    def is_stop_loss_triggered(
        cls,
        position_side: str,
        entry_price: float,
        current_price: float,
        stop_loss_price: float
    ) -> bool:
        """
        Check if stop-loss should be triggered.
        
        Args:
            position_side: "YES" or "NO"
            entry_price: Original entry price
            current_price: Current market price
            stop_loss_price: Calculated stop-loss price
            
        Returns:
            True if stop-loss should be triggered
        """
        _require_finite(current_price=current_price, stop_loss_price=stop_loss_price)
        # current_price is the held contract's own price (NO bid for a NO
        # position), so for both sides a stop fires when it falls to the stop.
        return current_price <= stop_loss_price
    
    @classmethod
    def calculate_pnl_at_stop_loss(
        cls,
        entry_price: float,
        stop_loss_price: float,
        quantity: int,
        side: str
    ) -> float:
        """
        Calculate P&L if stop-loss is triggered.
        
        Returns:
            Expected P&L (negative for loss)
        """
        _require_finite(entry_price=entry_price, stop_loss_price=stop_loss_price)
        # Prices are the held contract's own price for both sides.
        pnl_per_share = stop_loss_price - entry_price
        return pnl_per_share * quantity


# Convenience function for backward compatibility
def calculate_stop_loss_levels(
    entry_price: float,
    side: str,
    confidence: Optional[float] = None,
    **kwargs
) -> Dict[str, float]:
    """Convenience function that uses the StopLossCalculator class."""
    return StopLossCalculator.calculate_stop_loss_levels(
        entry_price=entry_price,
        side=side,
        confidence=confidence,
        **kwargs
    )
