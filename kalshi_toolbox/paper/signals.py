"""Adapt the directional decision job to a single paper observation."""
import asyncio
from contextlib import AsyncExitStack
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from kalshi_toolbox.clients.llm_types import TradingDecision
from kalshi_toolbox.paper import tracker
from kalshi_toolbox.paper.public import Book
from kalshi_toolbox.utils.strict_json import loads
from kalshi_toolbox.utils.balances import fixed_count


class ScanError(ValueError):
    """Safe to display. Never interpolate user, market or provider input."""


def read_decision(path: str, ticker: str) -> TradingDecision:
    file = Path(path).expanduser()
    if file.is_symlink() or not file.is_file():
        raise ScanError("Expected a regular local decision file.")
    with file.open("rb") as source:
        raw = source.read(16_385)
    if len(raw) > 16_384:
        raise ScanError("Decision file exceeds 16 KiB.")
    data = loads(raw.decode("utf-8"))
    fields = {"ticker", "action", "side", "confidence", "limit_price", "reasoning"}
    if not isinstance(data, dict) or set(data) - fields or data.get("ticker") != ticker:
        raise ScanError("Check the decision fields and matching ticker.")
    limit = data.get("limit_price")
    confidence = data.get("confidence")
    reason = data.get("reasoning", "")
    if (data.get("action") != "BUY" or data.get("side") not in ("YES", "NO")
            or type(limit) is not int or not 1 <= limit <= 99
            or type(confidence) not in (int, float) or not 0 <= confidence <= 1
            or not isinstance(reason, str)):
        raise ScanError("Expected BUY, YES or NO, a probability, and a whole-cent limit.")
    return TradingDecision("BUY", data["side"], confidence, limit, reason)


class _PaperContext:
    """Immutable market input and fictional sizing. No network or credentials."""

    def __init__(self, row: dict):
        self._row = row

    async def get_balance(self):
        return {"balance": 100_000, "portfolio_value": 0}

    async def get_positions(self, **kwargs):
        return {"market_positions": [], "cursor": ""}

    async def get_market(self, ticker: str):
        if ticker != self._row["ticker"]:
            raise ScanError("Unexpected paper market.")
        return {"market": self._row}


class _Forecast:
    """Share one decision across branches of the directional job."""

    def __init__(self, local, provider):
        self._decision = local
        self._provider = provider

    async def get_trading_decision(self, *, market_data, portfolio_data, news_summary):
        if portfolio_data:
            raise ScanError("Unexpected account context.")
        if self._decision is None:
            self._decision = await self._provider.get_trading_decision(
                market_data=market_data, portfolio_data={}, news_summary=news_summary,
            )
        if not isinstance(self._decision, TradingDecision):
            raise ScanError("The provider could not supply a decision. Check configuration and usage limits.")
        return self._decision


async def analyze(row: dict, quote: Book, local: TradingDecision | None, logger, *, allow_provider=False):
    """Ingest into an isolated analysis store. Log only the first supported draft."""
    from kalshi_toolbox.jobs.decide import make_decision_for_market
    from kalshi_toolbox.jobs.ingest import process_and_queue_markets
    from kalshi_toolbox.utils.database import DatabaseManager, Position

    if local is None and allow_provider is not True:
        raise ScanError("A local decision or explicit provider authorization is required.")
    # The provider prompt has fixed question and rules windows.
    if allow_provider and (len(quote.question) > 500 or len(quote.rules) > 4000):
        raise ScanError("Market terms exceed the model input window. No provider call was made.")
    fixed_count(row.get("volume_fp"))
    async with AsyncExitStack() as stack:
        db = DatabaseManager(db_path=tracker.analysis_path())
        stack.push_async_callback(db.close)
        await db.initialize()
        queue = asyncio.Queue()
        await process_and_queue_markets([row], db, queue, set(), logger)
        if queue.empty():
            return None
        market = replace(queue.get_nowait(), title=quote.question,
                         yes_price=float(quote.yes_ask), no_price=float(quote.no_ask))
        provider = None
        if local is None:
            from kalshi_toolbox.clients.xai_client import XAIClient

            provider = XAIClient(db_manager=db)
            stack.push_async_callback(provider.close)
        draft = await make_decision_for_market(
            market=market, db_manager=db, xai_client=_Forecast(local, provider),
            kalshi_client=_PaperContext(row), signal_only=True,
        )
    if draft is None:
        return None
    if (not isinstance(draft, Position) or draft.market_id != market.market_id
            or draft.status != "open" or draft.live is not False or draft.id is not None
            or draft.exit_order_id is not None or draft.side not in ("YES", "NO")
            or type(draft.quantity) is not int or draft.quantity < 1
            or type(draft.entry_price) not in (int, float)
            or Decimal(str(draft.entry_price)) != quote.ask(draft.side)
            or type(draft.confidence) not in (int, float) or not 0 <= draft.confidence <= 1
            or (draft.rationale is not None and not isinstance(draft.rationale, str))):
        raise ScanError("Inconsistent draft. Kept the signal ledger unchanged.")
    if draft.confidence < 0.55 or not quote.has_unit(draft.side):
        return None
    return draft
