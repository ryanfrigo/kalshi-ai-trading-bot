"""
OpenRouter client for multi-model AI-powered trading decisions.
Routes requests through OpenRouter's unified API to access Claude, GPT-4o,
Gemini, DeepSeek, and other frontier models for market analysis.
"""

import asyncio
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from json_repair import repair_json
from openai import APIStatusError, AsyncOpenAI

from kalshi_toolbox.clients.llm_types import TradingDecision, DailyUsageTracker
from kalshi_toolbox.clients.budget import DailyBudget, Reservation, add_cost, serialized
from kalshi_toolbox.clients.usage_record import amount
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.utils.logging_setup import TradingLoggerMixin
from kalshi_toolbox.utils.strict_json import loads


# ---------------------------------------------------------------------------
# Model registry: pricing per 1K tokens (USD)
# ---------------------------------------------------------------------------

class _BudgetExhausted(Exception):
    """Stop additional attempts when spend is uncertain or a request is disallowed."""


MODEL_PRICING: Dict[str, Dict[str, float]] = {
    "anthropic/claude-sonnet-4": {
        "input_per_1k": 0.003,
        "output_per_1k": 0.015,
    },
    "anthropic/claude-sonnet-4.5": {
        "input_per_1k": 0.003,
        "output_per_1k": 0.015,
    },
    "openai/o3": {
        "input_per_1k": 0.002,
        "output_per_1k": 0.008,
    },
    "openai/gpt-4.1": {
        "input_per_1k": 0.002,
        "output_per_1k": 0.008,
    },
    "google/gemini-2.5-pro-preview": {
        "input_per_1k": 0.00125,
        "output_per_1k": 0.01,
    },
    "google/gemini-2.5-flash-preview": {
        "input_per_1k": 0.00015,
        "output_per_1k": 0.0006,
    },
    "deepseek/deepseek-r1": {
        "input_per_1k": 0.0008,
        "output_per_1k": 0.002,
    },
    "google/gemini-3-pro-preview": {
        "input_per_1k": 0.002,
        "output_per_1k": 0.012,
    },
    "deepseek/deepseek-v3.2": {
        "input_per_1k": 0.00014,
        "output_per_1k": 0.00028,
    },
}

# Ordered fallback chain -- if the requested model fails, try the next one.
DEFAULT_FALLBACK_ORDER: List[str] = [
    "anthropic/claude-sonnet-4",
    "openai/gpt-4.1",
    "google/gemini-2.5-pro-preview",
    "deepseek/deepseek-r1",
]


# ---------------------------------------------------------------------------
# Per-model cost accumulator
# ---------------------------------------------------------------------------

@dataclass
class ModelCostTracker:
    """Accumulated cost data for a single model."""
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost: float = 0.0
    request_count: int = 0
    error_count: int = 0
    last_used: Optional[datetime] = None


# ---------------------------------------------------------------------------
# OpenRouterClient
# ---------------------------------------------------------------------------

class OpenRouterClient(DailyBudget, TradingLoggerMixin):
    """
    Async client that accesses multiple frontier models through OpenRouter.

    Provides the same interface as XAIClient (``get_completion`` and
    ``get_trading_decision``) so callers can swap providers transparently.

    Features:
        * Per-model cost tracking with model-specific pricing
        * Automatic fallback across models on failure
        * Exponential-backoff retry logic with rate-limit awareness
        * Daily cost tracking (via DailyUsageTracker from llm_types)
    """

    # Maximum number of retries for a single model before moving to fallback
    MAX_RETRIES_PER_MODEL: int = 3
    # Base delay (seconds) for exponential backoff
    BASE_BACKOFF: float = 1.0
    # Cap on backoff delay (seconds)
    MAX_BACKOFF: float = 30.0

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: str = "anthropic/claude-sonnet-4",
        db_manager: Any = None,
    ):
        self.api_key = api_key or settings.api.openrouter_api_key
        self.base_url = settings.api.openrouter_base_url
        self.default_model = default_model
        self.db_manager = db_manager

        # OpenAI-compatible async client pointed at OpenRouter
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=120.0,
            max_retries=0,  # We handle retries ourselves
        )

        # Default generation parameters
        self.temperature = settings.trading.ai_temperature
        self.max_tokens = settings.trading.ai_max_tokens

        # Per-model cost trackers
        self.model_costs: Dict[str, ModelCostTracker] = {
            m: ModelCostTracker(model=m) for m in MODEL_PRICING
        }

        # Aggregate cost tracking
        self.total_cost: float = 0.0
        self.request_count: int = 0
        self.reported_charges = 0
        self.estimated_charges = 0

        # Daily usage tracker (same pattern as XAIClient)
        self._usage_lock = asyncio.Lock()
        self._budget_write_failed = False
        self.usage_file = "logs/daily_openrouter_usage.pkl"
        self._db_cost_tasks: set = set()
        self.daily_tracker: DailyUsageTracker = self._load_daily_tracker()

        self.logger.info("OpenRouter client initialized")

    # ------------------------------------------------------------------
    # Mirror gateway charges to the database once
    # ------------------------------------------------------------------

    def _update_daily_cost(self, cost: float, *, hold: Reservation | None = None) -> None:
        super()._update_daily_cost(cost, hold=hold)
        if amount(cost):
            self._record_db_cost(cost)

    def _record_db_cost(self, cost: float) -> None:
        """Best-effort mirror of *cost* into the DB so decide.py's budget check binds."""
        if not self.db_manager:
            return
        try:
            task = asyncio.get_running_loop().create_task(
                self._upsert_db_cost(cost)
            )
            self._db_cost_tasks.add(task)
            task.add_done_callback(self._db_cost_tasks.discard)
        except Exception:
            self.logger.error("Could not schedule DB cost update.")

    async def _flush_db_costs(self) -> None:
        """Wait for pending DB spend writes, so a short job's last cost is not lost
        when asyncio.run cancels unfinished tasks."""
        if self._db_cost_tasks:
            # shield: a cancelled caller must not cancel the pending writes themselves
            await asyncio.shield(
                asyncio.gather(*list(self._db_cost_tasks), return_exceptions=True))

    async def _upsert_db_cost(self, cost: float) -> None:
        try:
            await self.db_manager.upsert_daily_cost(cost)
        except Exception:
            self.logger.error("Could not record daily cost in DB.")

    def _calculate_cost(
        self, model: str, input_tokens: int, output_tokens: int
    ) -> float:
        """Return the USD cost for the given token counts."""
        pricing = MODEL_PRICING.get(model)
        if pricing is None:
            # Unknown model -- use a conservative default
            return (input_tokens + output_tokens) * 0.00001

        input_cost = (input_tokens / 1000.0) * pricing["input_per_1k"]
        output_cost = (output_tokens / 1000.0) * pricing["output_per_1k"]
        return input_cost + output_cost

    def _estimate_billed_tokens(
        self, messages: List[Dict[str, str]], max_tokens: int
    ) -> Tuple[int, int]:
        """Conservative token estimate when the provider reports no usage:
        prompt chars / 4 for input, the full max_tokens for output."""
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
        return max(1, prompt_chars // 4), int(max_tokens)

    def _billed_usage(
        self, model: str, response: Any, messages: List[Dict[str, str]], max_tokens: int
    ) -> Tuple[int, int]:
        """Token counts for a reply that reached the API. Falls back to the
        estimate (with a WARNING) when usage is absent or reports zero tokens."""
        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "prompt_tokens", 0)
        output_tokens = getattr(usage, "completion_tokens", 0)
        if any(
            type(n) is not int or not 0 <= n <= 2**63 - 1 for n in (input_tokens, output_tokens)
        ):
            raise ValueError("Invalid usage counts")
        if input_tokens or output_tokens:
            return input_tokens, output_tokens
        input_tokens, output_tokens = self._estimate_billed_tokens(messages, max_tokens)
        self.logger.warning("OpenRouter reply had no usage data -- recording estimated cost")
        return input_tokens, output_tokens

    def _charge(self, model: str, response: Any, input_tokens: int, output_tokens: int) -> float:
        """Use the account charge when present, including an explicit zero."""
        usage = getattr(response, "usage", None)
        if hasattr(usage, "cost"):
            charge = usage.cost
            if not amount(charge):
                raise ValueError("Invalid provider charge")
            self.reported_charges += 1
            return float(charge)
        self.estimated_charges += 1
        return self._calculate_cost(model, input_tokens, output_tokens)

    async def _record_spend(
        self, model: str, input_tokens: int, output_tokens: int, cost: float, *, hold: Reservation | None = None
    ) -> None:
        """Book a cost against the model, client and daily trackers."""
        self._track_model_cost(model, input_tokens, output_tokens, cost)
        self.total_cost = add_cost(self.total_cost, cost)
        self.request_count += 1
        self._update_daily_cost(cost, hold=hold)
        await self._flush_db_costs()

    def _track_model_cost(
        self, model: str, input_tokens: int, output_tokens: int, cost: float
    ) -> None:
        """Update the per-model cost tracker."""
        tracker = self.model_costs.get(model)
        if tracker is None:
            tracker = ModelCostTracker(model=model)
            self.model_costs[model] = tracker

        tracker.input_tokens += input_tokens
        tracker.output_tokens += output_tokens
        tracker.total_cost = add_cost(tracker.total_cost, cost)
        tracker.request_count += 1
        tracker.last_used = datetime.now()

    # ------------------------------------------------------------------
    # Rate-limit / error helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rejection(exc: Exception) -> int | None:
        """Allow only explicit pre-generation rejections without billing evidence."""
        if not isinstance(exc, APIStatusError) or exc.status_code not in (
            400,
            401,
            402,
            403,
            429,
            503,
        ):
            return None
        if "x-generation-id" in exc.response.headers:
            return None
        try:
            body = loads(exc.response.content)
        except (ValueError, RuntimeError, RecursionError):
            return None
        if not isinstance(body, dict) or not isinstance(body.get("error"), dict):
            return None
        code = body["error"].get("code")
        if type(code) is not int or code != exc.status_code:
            return None
        # The SDK can unwrap a nested error. Check both representations, including metadata.
        stack = [body, exc.body]
        while stack:
            obj = stack.pop()
            if isinstance(obj, dict):
                if obj.keys() & {"usage", "cost", "choices", "id", "generation_id"}:
                    return None
                if "code" in obj and obj["code"] != code:
                    return None
                stack.extend(obj.values())
            elif isinstance(obj, list):
                stack.extend(obj)
        return code

    def _backoff_delay(self, attempt: int) -> float:
        """Compute exponential backoff delay for *attempt* (0-based)."""
        delay = self.BASE_BACKOFF * (2 ** attempt)
        return min(delay, self.MAX_BACKOFF)

    # ------------------------------------------------------------------
    # Fallback chain helper
    # ------------------------------------------------------------------

    def _build_fallback_chain(self, requested_model: Optional[str] = None) -> List[str]:
        """
        Return an ordered list of models to try.  The *requested_model* is
        first, followed by the remaining models from DEFAULT_FALLBACK_ORDER.
        """
        first = requested_model or self.default_model
        chain = [first]
        for model in DEFAULT_FALLBACK_ORDER:
            if model not in chain:
                chain.append(model)
        return chain

    # ------------------------------------------------------------------
    # Core completion request (single model, with retries)
    # ------------------------------------------------------------------

    async def _request_single_model(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Tuple[Optional[str], float, int, int]:
        """Return None for an interrupted generation with a known charge."""
        max_tokens = max_tokens or self.max_tokens
        response = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature if temperature is not None else self.temperature,
            max_tokens=max_tokens,
        )
        token_in, token_out = self._billed_usage(model, response, messages, max_tokens)
        choices = getattr(response, "choices", None) or []
        choice = choices[0] if choices else None
        message = getattr(choice, "message", None)
        # A successful HTTP status can still carry a provider error. Do not
        # trade on a partial answer or send its prompt to a fallback model.
        interrupted = (
            getattr(response, "error", None) is not None
            or getattr(choice, "error", None) is not None
            or getattr(choice, "finish_reason", None) not in (None, "stop")
            or getattr(message, "refusal", None) is not None
            or len(choices) > 1
        )
        if interrupted and not hasattr(getattr(response, "usage", None), "cost"):
            raise ValueError("Unconfirmed generation cost")
        charge = self._charge(model, response, token_in, token_out)
        if interrupted:
            return None, charge, token_in, token_out
        content = getattr(message, "content", None)
        return content if isinstance(content, str) else "", charge, token_in, token_out

    async def _billed_request(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: Optional[float],
        max_tokens: Optional[int],
    ) -> Tuple[str, float, int, int]:
        """Reserve before each dispatch. Ambiguous failures stop every fallback."""
        for attempt in range(self.MAX_RETRIES_PER_MODEL):
            if attempt and not await self._check_daily_limits():
                raise _BudgetExhausted
            hold = self._reserve_request()
            if hold is None:
                raise _BudgetExhausted
            prior_reported = self.reported_charges
            try:
                result = await self._request_single_model(
                    messages=messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception as exc:
                if model in self.model_costs:
                    self.model_costs[model].error_count += 1
                status = self._rejection(exc)
                if status is None or not self._release_rejected(hold):
                    self._budget_write_failed = True
                    self.daily_tracker.is_exhausted = True
                    self.logger.error("Unconfirmed AI charge. Reconcile billing before resuming.")
                    raise _BudgetExhausted from None
                if status in (401, 402, 403):
                    self.logger.warning(
                        "Provider access or credit restriction. No fallback attempted."
                    )
                    raise _BudgetExhausted from None
                if status == 400:
                    raise ValueError("Model rejected request") from None
                retry_after = exc.response.headers.get("retry-after")
                seconds = self._backoff_delay(attempt) * (2 if status == 429 else 1)
                if retry_after is not None:
                    if (
                        not retry_after.isascii()
                        or not retry_after.isdigit()
                        or len(retry_after) > 3
                    ):
                        raise _BudgetExhausted from None
                    seconds = max(seconds, int(retry_after))
                    if seconds > self.MAX_BACKOFF or attempt + 1 == self.MAX_RETRIES_PER_MODEL:
                        raise _BudgetExhausted from None
                if attempt + 1 < self.MAX_RETRIES_PER_MODEL:
                    await asyncio.sleep(seconds)
                continue
            content, cost, token_in, token_out = result
            # The provider can bill an empty or unparsable response.
            await self._record_spend(model, token_in, token_out, cost, hold=hold)
            if self._budget_write_failed:
                raise _BudgetExhausted
            await self._log_query(token_in + token_out, cost, self.reported_charges > prior_reported)
            if not content:
                if model in self.model_costs:
                    self.model_costs[model].error_count += 1
                if content is None:
                    raise _BudgetExhausted
                raise ValueError("Empty model response")
            return content, cost, token_in, token_out
        raise ValueError("Provider rejected each attempt")

    # ------------------------------------------------------------------
    # Public API: get_completion
    # ------------------------------------------------------------------

    @serialized
    async def get_completion(
        self,
        prompt: str,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        strategy: str = "unknown",
        query_type: str = "completion",
        market_id: Optional[str] = None,
    ) -> Optional[str]:
        """
        Get a completion from the best available OpenRouter model.

        Falls back through the model chain if the requested model fails.
        Returns None if daily limits are exceeded or all models fail.
        """
        if not await self._check_daily_limits():
            return None

        messages = [{"role": "user", "content": prompt}]
        fallback_chain = self._build_fallback_chain(model)

        for idx, candidate_model in enumerate(fallback_chain):
            # Recheck the budget before every fallback attempt (first was checked above).
            if idx > 0 and not await self._check_daily_limits():
                return None
            try:
                content, *_ = await self._billed_request(
                    messages=messages,
                    model=candidate_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

                return content

            except _BudgetExhausted:
                return None
            except Exception:
                self.logger.warning("Model failed, trying next in fallback chain")
                continue

        self.logger.error("All OpenRouter models failed for get_completion")
        return None

    # ------------------------------------------------------------------
    # Public API: get_trading_decision
    # ------------------------------------------------------------------

    @serialized
    async def get_trading_decision(
        self,
        market_data: Dict[str, Any],
        portfolio_data: Dict[str, Any],
        news_summary: str = "",
        model: Optional[str] = None,
    ) -> Optional[TradingDecision]:
        """
        Obtain a structured trading decision from an OpenRouter model.

        The method builds a prompt, queries the model (with fallback), and
        parses the JSON response into a ``TradingDecision`` object.
        """
        if not await self._check_daily_limits():
            return None

        prompt = self._build_trading_prompt(market_data, portfolio_data, news_summary)
        messages = [{"role": "user", "content": prompt}]
        fallback_chain = self._build_fallback_chain(model)

        for idx, candidate_model in enumerate(fallback_chain):
            # Recheck the budget before every fallback attempt (first was checked above).
            if idx > 0 and not await self._check_daily_limits():
                return None
            try:
                content, *_ = await self._billed_request(
                    messages=messages,
                    model=candidate_model,
                    temperature=0.1,  # Low temperature for structured output
                    max_tokens=4000,
                )

                decision = self._parse_trading_decision(content)

                if decision is not None:
                    return decision

                self.logger.warning("Failed to parse trading decision from model response")

            except _BudgetExhausted:
                return None
            except Exception:
                self.logger.warning("Model failed for trading decision, trying fallback")
                continue

        self.logger.error("All OpenRouter models failed for get_trading_decision")
        return None

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _build_trading_prompt(
        self,
        market_data: Dict[str, Any],
        portfolio_data: Dict[str, Any],
        news_summary: str,
    ) -> str:
        """Build a concise trading-decision prompt."""
        title = market_data.get("title", "Unknown Market")
        # Support both new dollar-denominated and legacy cent-based API fields
        if "yes_bid_dollars" in market_data:
            yes_price = (float(market_data.get("yes_bid_dollars", 0) or 0) + float(market_data.get("yes_ask_dollars", 0) or 0)) / 2
            no_price = (float(market_data.get("no_bid_dollars", 0) or 0) + float(market_data.get("no_ask_dollars", 0) or 0)) / 2
        else:
            yes_price = (market_data.get("yes_bid", 0) + market_data.get("yes_ask", 100)) / 2
            no_price = (market_data.get("no_bid", 0) + market_data.get("no_ask", 100)) / 2
        volume = int(float(market_data.get("volume_fp", 0) or market_data.get("volume", 0) or 0))
        days_to_expiry = market_data.get("days_to_expiry", "Unknown")
        rules = market_data.get("rules", "No specific rules provided")

        cash = portfolio_data.get("cash", portfolio_data.get("balance", 1000))
        max_trade_value = portfolio_data.get(
            "max_trade_value",
            cash * settings.trading.max_position_size_pct / 100,
        )

        truncated_news = (
            news_summary[:800] + "..." if len(news_summary) > 800 else news_summary
        )

        return f"""Analyze this prediction market and provide a trading decision.

Market: {title}
Rules: {rules}
YES price: {yes_price}c | NO price: {no_price}c | Volume: ${volume:,.0f}
Days to expiry: {days_to_expiry}

Available cash: ${cash:,.2f} | Max trade value: ${max_trade_value:,.2f}

News/Context:
{truncated_news}

Instructions:
- Estimate the true probability of the event.
- Only trade if your estimated edge (|your_probability - market_price/100|) exceeds 10%.
- Confidence must be >60% to recommend a trade.
- Return ONLY a JSON object in the following format (no markdown, no extra text):

{{"action": "BUY", "side": "YES", "limit_price": 55, "confidence": 0.72, "reasoning": "brief explanation"}}

If you do not recommend trading, use action "SKIP":

{{"action": "SKIP", "side": "YES", "limit_price": 0, "confidence": 0.40, "reasoning": "insufficient edge"}}
"""

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_trading_decision(self, response_text: str) -> Optional[TradingDecision]:
        """
        Extract a TradingDecision from model output.

        Handles JSON wrapped in markdown code fences or bare JSON objects.
        Falls back to json_repair for malformed output.
        """
        try:
            # Try markdown code fence first
            json_match = re.search(r"```(?:json)?\s*(.*?)\s*```", response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                # Bare JSON object
                json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                else:
                    self.logger.warning("No JSON found in trading decision response")
                    return None

            # Attempt standard parse first, then repair
            try:
                data = json.loads(json_str)
            except json.JSONDecodeError:
                repaired = repair_json(json_str)
                if repaired:
                    data = json.loads(repaired)
                else:
                    self.logger.warning("JSON repair returned empty result")
                    return None

            # Normalise action
            action = data.get("action", "SKIP").upper()
            if action in ("BUY_YES", "BUY_NO", "BUY"):
                action = "BUY"
            elif action in ("SELL",):
                action = "SELL"
            else:
                action = "SKIP"

            side = str(data.get("side", "YES")).strip().lower()
            confidence = float(data.get("confidence", 0.5))
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                self.logger.warning("Rejecting decision: confidence out of range")
                return None

            raw_price = data.get("limit_price")
            limit_price = None
            if action in ("BUY", "SELL"):
                if side not in ("yes", "no"):
                    self.logger.warning("Rejecting decision: invalid side")
                    return None
                price = float(raw_price) if raw_price is not None else float("nan")
                if not math.isfinite(price) or not 1 <= price <= 99:
                    self.logger.warning("Rejecting decision: invalid limit_price")
                    return None
                limit_price = int(price)
            elif raw_price is not None:
                limit_price = int(float(raw_price))
            side = side.upper()

            reasoning = data.get("reasoning")
            # Model text (market titles can steer it): stored and copied into exit rows, so cap it.
            reasoning = reasoning.strip()[:1000] if isinstance(reasoning, str) and reasoning.strip() else None

            return TradingDecision(
                action=action,
                side=side,
                confidence=confidence,
                limit_price=limit_price,
                reasoning=reasoning,
            )

        except Exception:
            self.logger.error("Error parsing trading decision")
            return None

    # ------------------------------------------------------------------
    # Query logging
    # ------------------------------------------------------------------

    async def _log_query(self, tokens: int, cost_usd: float, reported: bool) -> None:
        """Store only fixed categories and usage. No user or model text in diagnostics."""
        if not self.db_manager:
            return
        try:
            from kalshi_toolbox.utils.database import LLMQuery

            await self.db_manager.log_llm_query(
                LLMQuery(
                    timestamp=datetime.now(),
                    strategy="unassigned",
                    query_type="reported_charge" if reported else "estimated_charge",
                    market_id=None,
                    prompt="[withheld]",
                    response="[withheld]",
                    tokens_used=tokens,
                    cost_usd=cost_usd,
                )
            )
        except Exception:
            self.logger.error("The optional AI usage log could not be written.")

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_cost_summary(self) -> Dict[str, Any]:
        """Return a summary of costs across all models."""
        per_model = {}
        for model, tracker in self.model_costs.items():
            if tracker.request_count > 0 or tracker.error_count > 0:
                per_model[model] = {
                    "requests": tracker.request_count,
                    "errors": tracker.error_count,
                    "input_tokens": tracker.input_tokens,
                    "output_tokens": tracker.output_tokens,
                    "total_cost": round(tracker.total_cost, 6),
                    "last_used": tracker.last_used.isoformat() if tracker.last_used else None,
                }
        return {
            "total_cost": round(self.total_cost, 6),
            "total_requests": self.request_count,
            "daily_cost": round(self.daily_tracker.total_cost, 6),
            "daily_limit": self.daily_tracker.daily_limit,
            "daily_exhausted": self.daily_tracker.is_exhausted,
            "reported_charges": getattr(self, "reported_charges", 0),
            "estimated_charges": getattr(self, "estimated_charges", 0),
            "per_model": per_model,
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Shut down the underlying HTTP client."""
        await self._flush_db_costs()
        try:
            await self.client.close()
        except Exception:
            pass
        self.logger.info("OpenRouter client closed")
