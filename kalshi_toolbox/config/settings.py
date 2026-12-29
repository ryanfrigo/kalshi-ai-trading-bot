"""
Configuration settings for the Kalshi trading system.
Manages trading parameters, API configurations, and risk management settings.
"""

import os
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv

from kalshi_toolbox.utils.paths import project_root

# Load environment variables: first the .env that `kalshi-bot setup` writes, then any .env
# found upward from this file. Neither call replaces a variable that is already set.
load_dotenv(project_root() / ".env")
load_dotenv()


@dataclass
class APIConfig:
    """API configuration settings."""
    kalshi_api_key: str = field(default_factory=lambda: os.getenv("KALSHI_API_KEY", ""))
    kalshi_base_url: str = "https://api.elections.kalshi.com"  # Updated to new API endpoint
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openrouter_api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    openai_base_url: str = "https://api.openai.com/v1"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # xai_api_key removed — all models now route through OpenRouter


@dataclass
class SentimentConfig:
    """News and sentiment analysis configuration."""
    enabled: bool = True
    rss_feeds: List[str] = field(default_factory=lambda: [
        "https://feeds.bbci.co.uk/news/rss.xml",
        "https://feeds.bbci.co.uk/news/world/rss.xml",
        "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml",
        "https://feeds.bbci.co.uk/news/business/rss.xml",
    ])
    sentiment_model: str = "google/gemini-3.1-flash-lite"  # Fast/cheap for sentiment ($0.25/M in, $1.50/M out)
    cache_ttl_minutes: int = 30
    max_articles_per_source: int = 10
    relevance_threshold: float = 0.3


# Trading strategy configuration: conservative defaults.
@dataclass
class TradingConfig:
    """Trading strategy configuration."""
    # Position sizing and risk management
    max_position_size_pct: float = 10.0  # 10% per position
    max_daily_loss_pct: float = 5.0     # 5% daily loss limit
    max_positions: int = 10              # 10 concurrent positions
    min_balance: float = 100.0          # $100 minimum balance
    
    # Market filtering criteria — DISCIPLINED
    min_volume: float = 500.0           # Higher volume requirement
    max_time_to_expiry_days: int = 14   # Shorter timeframes
    
    # AI decision making — DATA-DRIVEN THRESHOLDS  
    min_confidence_to_trade: float = 0.45   # 45% confidence minimum
    
    # Category-specific confidence adjustments (applied as multipliers to base threshold)
    category_confidence_adjustments: Dict[str, float] = field(default_factory=lambda: {
        "sports": 0.90,      # Sports: lower threshold
        "economics": 1.15,   # Economics showed -70% ROI, higher threshold required  
        "politics": 1.05,    # Slight increase for political volatility
        "default": 1.0       # Base multiplier for other categories
    })
    
    scan_interval_seconds: int = 60      # Trading-cycle cadence in bot.TradingBot._run_trading_cycles
    
    # AI model configuration
    primary_model: str = "anthropic/claude-sonnet-4.5"  # Primary model via OpenRouter
    fallback_model: str = "deepseek/deepseek-v3.2"  # Fallback model via OpenRouter
    ai_temperature: float = 0  # Lower temperature for more consistent JSON output
    ai_max_tokens: int = 8000    # Reasonable limit for reasoning models
    
    # Position sizing (LEGACY - now using Kelly-primary approach)
    default_position_size: float = 3.0  # Now using Kelly Criterion as primary method
    position_size_multiplier: float = 1.0  # Multiplier for AI confidence
    
    # Kelly Criterion settings (PRIMARY position sizing method) — DISCIPLINED
    use_kelly_criterion: bool = True        # Use Kelly Criterion for position sizing (PRIMARY METHOD)
    kelly_fraction: float = 0.25            # Quarter-Kelly
    max_single_position: float = 0.03       # 3% max position cap
    
    # Live trading mode control
    live_trading_enabled: bool = field(default_factory=lambda: os.getenv("LIVE_TRADING_ENABLED", "false").lower() == "true")
    paper_trading_mode: bool = field(default_factory=lambda: os.getenv("LIVE_TRADING_ENABLED", "false").lower() != "true")
    
    # Trading frequency - MORE FREQUENT
    position_check_interval: int = 15       # Check positions every 15 seconds
    max_trades_per_hour: int = 20           # Allow more trades per hour
    run_interval_minutes: int = 10          # Run more frequently
    num_processor_workers: int = 5      # Number of concurrent market processor workers
    
    # Market selection preferences
    preferred_categories: List[str] = field(default_factory=lambda: [])
    excluded_categories: List[str] = field(default_factory=lambda: [])
    
    # High-confidence, near-expiry strategy
    enable_high_confidence_strategy: bool = True
    high_confidence_threshold: float = 0.95  # LLM confidence needed
    high_confidence_market_odds: float = 0.90 # Market price to look for
    high_confidence_expiry_hours: int = 24   # Max hours until expiry

    # AI trading criteria - MORE PERMISSIVE
    max_analysis_cost_per_decision: float = 0.15  # Allow higher cost per decision
    min_confidence_threshold: float = 0.45  # Lower confidence threshold

    # Cost control and market analysis frequency - MORE PERMISSIVE
    daily_ai_budget: float = 10.0  # Higher daily budget
    max_ai_cost_per_decision: float = 0.08  # Higher per-decision cost
    analysis_cooldown_hours: int = 3  # Shorter cooldown
    max_analyses_per_market_per_day: int = 4  # More analyses per day
    
    # Daily AI spending limits - SAFETY CONTROLS
    # Default is $10/day — conservative limit to prevent runaway API spend.
    # Raise via DAILY_AI_COST_LIMIT env var or by editing this value directly.
    # e.g. export DAILY_AI_COST_LIMIT=25  (for more aggressive scanning)
    daily_ai_cost_limit: float = field(default_factory=lambda: float(os.getenv("DAILY_AI_COST_LIMIT", "10.0")))
    enable_daily_cost_limiting: bool = True  # Enable daily cost limits
    sleep_when_limit_reached: bool = True  # Sleep until next day when limit reached

    # Enhanced market filtering to reduce analyses - MORE PERMISSIVE
    min_volume_for_ai_analysis: float = 200.0  # Much lower threshold
    exclude_low_liquidity_categories: List[str] = field(default_factory=lambda: [
        # REMOVED weather and entertainment - trade all categories
    ])

    # Skip the news search for low-volume markets (read in kalshi_toolbox/jobs/decide.py)
    skip_news_for_low_volume: bool = True   # Skip expensive searches for low volume
    news_search_volume_threshold: float = 1000.0  # News threshold


@dataclass
class LoggingConfig:
    """Logging configuration."""
    log_level: str = "DEBUG"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_file: str = "logs/trading_system.log"
    enable_file_logging: bool = True
    enable_console_logging: bool = True
    max_log_file_size: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5


# UNIFIED TRADING SYSTEM CONFIGURATION
# These settings control the multi-strategy example trading system

# === CAPITAL ALLOCATION ACROSS STRATEGIES ===
# Allocate capital across different trading approaches
market_making_allocation: float = 0.40  # 40% for market making (spread profits)
directional_allocation: float = 0.50    # 50% for directional trading (AI predictions) 
arbitrage_allocation: float = 0.10      # 10% for arbitrage opportunities

  # === PORTFOLIO OPTIMIZATION SETTINGS ===
# Kelly Criterion is now the PRIMARY position sizing method (moved to TradingConfig)
# total_capital: DYNAMICALLY FETCHED from Kalshi balance - never hardcoded!
use_risk_parity: bool = True            # Equal risk allocation vs equal capital
rebalance_hours: int = 6                # Rebalance portfolio every 6 hours
min_position_size: float = 5.0          # Minimum position size ($5 vs $10)
max_opportunities_per_batch: int = 50   # Limit opportunities to prevent optimization issues

# === RISK MANAGEMENT LIMITS ===
# Portfolio-level risk constraints: conservative defaults.
max_volatility: float = 0.40            # 40% volatility max
max_correlation: float = 0.70           # 70% correlation max
max_drawdown: float = 0.15              # 15% peak-to-trough limit (risk governor)
max_family_exposure: float = 0.15       # 15% correlated-family cap
max_sector_exposure: float = 0.30       # 30% sector concentration

# === PERFORMANCE TARGETS ===
# System performance objectives - MORE AGGRESSIVE FOR MORE TRADES
target_sharpe: float = 0.3              # Lower Sharpe requirement
target_return: float = 0.15             # Higher return target
min_trade_edge: float = 0.08           # Lower edge requirement
min_confidence_for_large_size: float = 0.50  # Lower confidence requirement

# === DYNAMIC EXIT STRATEGIES ===
# Enhanced exit strategy settings - MORE AGGRESSIVE
use_dynamic_exits: bool = True
profit_threshold: float = 0.20          # Take profits sooner
loss_threshold: float = 0.15            # Allow larger losses
confidence_decay_threshold: float = 0.25  # Allow more confidence decay
max_hold_time_hours: int = 240          # Hold longer
volatility_adjustment: bool = True      # Adjust exits based on volatility

# === MARKET MAKING STRATEGY ===
# Settings for limit order market making - MORE AGGRESSIVE
enable_market_making: bool = True       # Enable market making strategy
min_spread_for_making: float = 0.01     # Accept smaller spreads
max_inventory_risk: float = 0.15        # Allow higher inventory risk
order_refresh_minutes: int = 15         # Refresh orders every 15 minutes
max_orders_per_market: int = 4          # Maximum orders per market (2 each side)

# === MARKET SELECTION (ENHANCED FOR MORE OPPORTUNITIES) ===
# Removed time restrictions - trade ANY deadline with dynamic exits!
# max_time_to_expiry_days: REMOVED      # No longer used - trade any timeline!
min_volume_for_analysis: float = 200.0  # Much lower minimum volume
min_volume_for_market_making: float = 500.0  # Lower volume for market making
min_price_movement: float = 0.02        # Lower minimum range
max_bid_ask_spread: float = 0.15        # Allow wider spreads
min_confidence_long_term: float = 0.45  # Lower confidence for distant expiries

# === SYSTEM BEHAVIOR ===
# Overall system behavior settings
unified_system_enabled: bool = True     # Enable the unified example system
fallback_to_legacy: bool = True         # Fallback to legacy system if needed
log_level: str = "INFO"                 # Logging level
performance_monitoring: bool = True     # Enable performance monitoring

# === OPTIONAL FEATURES ===
cross_market_arbitrage: bool = False    # Enable when arbitrage module ready
sentiment_analysis: bool = True         # News sentiment analysis (ENABLED)
websocket_streaming: bool = True        # WebSocket real-time data (ENABLED)
options_strategies: bool = False        # Complex options strategies (future)
algorithmic_execution: bool = False     # Smart order execution (future)


@dataclass
class Settings:
    """Main settings class combining all configuration."""
    api: APIConfig = field(default_factory=APIConfig)
    trading: TradingConfig = field(default_factory=TradingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    sentiment: SentimentConfig = field(default_factory=SentimentConfig)

    def validate(self) -> bool:
        """Validate configuration settings."""
        if not self.api.kalshi_api_key:
            raise ValueError("KALSHI_API_KEY environment variable is required")

        if self.trading.max_position_size_pct <= 0 or self.trading.max_position_size_pct > 100:
            raise ValueError("max_position_size_pct must be between 0 and 100")

        if self.trading.min_confidence_to_trade <= 0 or self.trading.min_confidence_to_trade > 1:
            raise ValueError("min_confidence_to_trade must be between 0 and 1")

        return True


# Global settings instance
settings = Settings()

# Offline simulations need no key. Keep CLI JSON on stdout machine-readable
# while preserving diagnostics for configured accounts.
if settings.api.kalshi_api_key:
    try:
        settings.validate()
    except ValueError as exc:
        import sys

        print(f"Configuration validation error: {exc}", file=sys.stderr)
