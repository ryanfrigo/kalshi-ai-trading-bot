"""Trusted Python strategies for the paper study. No file loading or order client."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterable

from kalshi_toolbox.proposals import parse_proposal
from kalshi_toolbox.workbench import Decision, Rule, decide

if TYPE_CHECKING:
    from kalshi_toolbox.paper.study import Snapshot


@dataclass(frozen=True)
class Strategy:
    """A trusted decide(market) callback with independent size and price ceilings.

    The function sees a fresh dictionary of observable data for each quote.
    Return None or the same buy proposal as in the daily backtest. With
    forecasts=True the callback requires a timely YES forecast (model_prob).
    The function is responsible for selection and any required minimum edge.
    """

    decide: Callable[[dict], dict | None]
    forecasts: bool = False
    limit: int = 60
    size: int = 5
    move: int = 0
    cost: int = 0

    def __post_init__(self):
        if not callable(self.decide) or type(self.forecasts) is not bool:
            raise ValueError("Expected a decision function and a boolean forecast flag")
        Rule("forecast", limit=self.limit, size=self.size, move=self.move, cost=self.cost)
        if self.cost and not self.forecasts:
            raise ValueError("Only forecast strategies have a per-quote forecast cost")

    @property
    def method(self) -> str:
        return "forecast" if self.forecasts else "custom"


@dataclass(frozen=True)
class _Proposal:
    side: str
    count: int
    limit: int
    est_prob: float


@dataclass(frozen=True)
class Plan:
    """One validated set of proposals, private to this replay and its stresses."""

    method: str
    cost: int
    move: int
    calls: int
    proposals: tuple[_Proposal | None, ...]

    def order(self, index: int, item: Snapshot, pct: int | None) -> Decision:
        intent = self.proposals[index]
        if intent is None:
            reason = "missing" if self.method == "forecast" and pct is None else "pass"
            return Decision("", 0, 0, 0, 0, 0, self.cost, reason)
        if item.book is None:
            raise ValueError("Missing book for proposal")
        limits = Rule(intent.side, size=intent.count, limit=intent.limit, move=self.move)
        return decide(item.book.quote, limits)._replace(cost=self.cost)

    def details(self, index: int) -> dict:
        intent = self.proposals[index]
        return {
            "requested": intent.count if intent else None,
            "limit_cents": intent.limit if intent else None,
            "est_prob": intent.est_prob if intent else None,
        }


def prepare(
    strategy: Strategy, books: list[Snapshot], answers: Iterable[tuple[int | None, bool]],
) -> Plan:
    """Record each proposal once, including quotes later skipped by a portfolio."""
    result: list[_Proposal | None] = []
    calls = 0
    for item, (pct, _) in zip(books, answers, strict=True):
        if item.book is None or strategy.forecasts and pct is None:
            result.append(None)
            continue
        book = item.book.quote
        market = {
            "ticker": item.ticker, "event_ticker": item.event,
            "ts": item.at.isoformat(), "close": item.close.isoformat(),
            "yes_ask": book.yes_ask / 100, "no_ask": book.no_ask / 100,
            "yes_bid": (100 - book.no_ask) / 100, "no_bid": (100 - book.yes_ask) / 100,
            "yes_depth": book.yes_depth, "no_depth": book.no_depth,
        }
        if strategy.forecasts and pct is not None:
            market["model_prob"] = pct / 100
        calls += 1
        proposed = strategy.decide(market)
        if proposed is None:
            result.append(None)
            continue
        values = parse_proposal(proposed, item.ticker)
        ask = book.yes_ask if values["side"] == "yes" else book.no_ask
        price = ask if values["price"] is None else round(values["price"] * 100)
        result.append(_Proposal(
            values["side"], min(strategy.size, values["count"] or strategy.size),
            min(strategy.limit, price), values["est_prob"],
        ))
    return Plan(strategy.method, strategy.cost, strategy.move, calls, tuple(result))
