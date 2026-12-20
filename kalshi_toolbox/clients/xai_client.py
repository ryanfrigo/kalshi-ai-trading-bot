"""
xai_client.py — historical name; this is now the OpenRouter client wrapper.

The direct xAI dependency was removed when the project moved to a single
OpenRouter API key. The class kept the ``XAIClient`` name for compatibility,
but every call routes through kalshi_toolbox/clients/openrouter_client.py.

This file holds:
 1. The ``TradingDecision`` and ``DailyUsageTracker`` dataclasses, used
    across the codebase.
 2. The ``XAIClient`` wrapper, which adds a persistent daily-cost tracker
    on top of the OpenRouter client.
"""

import asyncio
from typing import Dict, Optional

from kalshi_toolbox.clients.budget import DailyBudget, add_cost, serialized
from kalshi_toolbox.clients.usage_record import amount
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.utils.logging_setup import TradingLoggerMixin


# ---------------------------------------------------------------------------
# Shared dataclasses — canonical home is kalshi_toolbox.clients.llm_types; re-exported here
# for backward compatibility with the legacy callers that still import them from
# xai_client (the live gateway openrouter_client now imports llm_types directly).
# ---------------------------------------------------------------------------

from kalshi_toolbox.clients.llm_types import TradingDecision, DailyUsageTracker  # noqa: E402,F401


# ---------------------------------------------------------------------------
# XAIClient — cost-tracking wrapper (delegates completions to OpenRouter)
# ---------------------------------------------------------------------------

class XAIClient(DailyBudget, TradingLoggerMixin):
    """
    Compatibility shim that replaces the old xAI SDK client.

    All completions are forwarded to OpenRouter.  The daily-cost-tracking
    interface (daily_tracker, _check_daily_limits, _update_daily_cost) is
    preserved so that existing callers (bot) continue to work
    without modification.
    """

    def __init__(self, api_key: Optional[str] = None, db_manager=None):
        # api_key is accepted but ignored (no longer used for xAI direct calls)
        self.db_manager = db_manager

        # Model config — read from settings so they stay in sync
        self.primary_model = settings.trading.primary_model
        self.fallback_model = settings.trading.fallback_model
        self.temperature = settings.trading.ai_temperature
        self.max_tokens = settings.trading.ai_max_tokens

        # Cost tracking (aggregate across all delegated calls)
        self.total_cost = 0.0
        self.request_count = 0

        # Daily usage tracking (persisted to disk)
        self._usage_lock = asyncio.Lock()
        self._budget_write_failed = False
        self.usage_file = "logs/daily_ai_usage.pkl"
        self.daily_tracker = self._load_daily_tracker()

        # Lazy OpenRouter client (initialised on first LLM call)
        self._openrouter_client = None

        self.logger.info(
            "XAIClient (OpenRouter delegate) initialized",
            primary_model=self.primary_model,
            daily_limit=self.daily_tracker.daily_limit,
            today_cost=self.daily_tracker.total_cost,
            today_requests=self.daily_tracker.request_count,
        )

    # ------------------------------------------------------------------
    # Daily cost tracking
    # ------------------------------------------------------------------

    def _get_openrouter_client(self):
        """Lazy-init OpenRouter client."""
        if self._openrouter_client is None:
            try:
                from kalshi_toolbox.clients.openrouter_client import OpenRouterClient
                self._openrouter_client = OpenRouterClient(db_manager=self.db_manager)
                self.logger.info("OpenRouter client initialised (via XAIClient shim)")
            except Exception as e:
                self.logger.error(f"Failed to init OpenRouter client: {e}")
        return self._openrouter_client

    async def _delegate(self, client, method, **kwargs):
        """One invocation can produce several charged attempts and no usable answer."""
        before = client.total_cost
        start_count = getattr(client, "request_count", None)
        answer = None
        try:
            answer = await method(**kwargs)
        except Exception:
            self.logger.error("The delegated model request failed.")
        finally:
            after = client.total_cost
            end_count = getattr(client, "request_count", None)
            if not amount(before) or not amount(after) or after < before:
                self._budget_write_failed = True
            else:
                charge = add_cost(after, -before)
                count = (
                    end_count - start_count
                    if type(start_count) is int and type(end_count) is int
                    else int(answer is not None or charge > 0)
                )
                if count < 0 or (count == 0 and charge > 0):
                    self._budget_write_failed = True
                elif count:
                    self.request_count += count
                    self.total_cost = add_cost(self.total_cost, charge)
                    self._update_daily_cost(charge, requests=count)
        return None if self._budget_write_failed else answer

    @serialized
    async def get_completion(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        strategy: str = "unknown",
        query_type: str = "completion",
        market_id: Optional[str] = None,
    ) -> Optional[str]:
        """
        Get a completion via OpenRouter.  Delegates to OpenRouterClient and
        updates the local daily cost tracker so that bot's limit
        checks stay accurate.
        """
        if not await self._check_daily_limits():
            return None

        client = self._get_openrouter_client()
        if client is None:
            return None

        return await self._delegate(
            client,
            client.get_completion,
            prompt=prompt,
            model=self.primary_model,
            max_tokens=max_tokens or self.max_tokens,
            temperature=temperature if temperature is not None else self.temperature,
            strategy=strategy,
            query_type=query_type,
            market_id=market_id,
        )

    @serialized
    async def get_trading_decision(
        self,
        market_data: Dict,
        portfolio_data: Dict,
        news_summary: str = "",
    ) -> Optional[TradingDecision]:
        """Get a trading decision via OpenRouter."""
        if not await self._check_daily_limits():
            return None

        client = self._get_openrouter_client()
        if client is None:
            return None

        return await self._delegate(
            client,
            client.get_trading_decision,
            market_data=market_data,
            portfolio_data=portfolio_data,
            news_summary=news_summary,
            model=self.primary_model,
        )

    async def search(self, query: str, max_length: int = 300) -> str:
        """
        Search stub — returns an empty fallback string.
        Live search via xAI has been removed; integrate a web-search tool
        if news context is needed.
        """
        self.logger.debug("XAIClient.search called — returning empty fallback (xAI search removed)")
        return f"[Search unavailable: xAI search dependency removed. Query: {query[:80]}]"

    async def close(self) -> None:
        """Clean up resources."""
        if self._openrouter_client:
            await self._openrouter_client.close()
        self.logger.info(
            "XAIClient closed",
            total_estimated_cost=self.total_cost,
            total_requests=self.request_count,
        )
