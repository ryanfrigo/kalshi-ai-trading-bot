"""Replay a ``decide`` function through market snapshots, day by day.

Every order goes through ``place_guarded_order`` with a real ``RiskGovernor``,
so a replay obeys the same halt, position cap and cash cap as a live run.

A strategy is one function::

    def decide(market: dict) -> dict | None

``market`` is one snapshot row: ``ticker``, ``cat``, ``yes_ask``, ``yes_bid``,
``no_ask``, ``no_bid``, ``last``, ``vol24``, ``vol``, ``oi``, ``close``, ``ts``.
Return ``None`` to pass, or an order: ``{"side": "yes" | "no", "est_prob": p}``
with ``p`` your probability that the side wins. Optional keys: ``price``
(a whole-cent dollar limit such as 0.45, defaulting to the ask), ``count``
(a positive integer) and ``rationale``. To skip a trade, return ``None``.

The backtest command calls the rule once per open row, oldest snapshot
first. It saves signals before replaying the portfolio. Direct calls to
``replay`` only evaluate eligible entries. Neither interface sandboxes Python.
"""
from __future__ import annotations

import tempfile
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from kalshi_toolbox.agent.toolbelt import place_guarded_order
from kalshi_toolbox.risk.risk_governor import RiskGovernor
from kalshi_toolbox.sim.exchange import SimExchange, parse_ts

MIN_SETTLED_FOR_VERDICT = 30


@dataclass
class ReplayResult:
    start_cash: float
    days: int = 0
    halted_days: int = 0
    end_cash: float = 0.0
    end_equity: float = 0.0
    fees: float = 0.0
    entries: List[Dict[str, Any]] = field(default_factory=list)   # every fill
    trades: List[Dict[str, Any]] = field(default_factory=list)    # closed positions
    open: List[Dict[str, Any]] = field(default_factory=list)      # still held at the end
    refused: Counter = field(default_factory=Counter)
    equity_curve: List[Tuple[str, float]] = field(default_factory=list)


def _validate_count(count: Any, source: str) -> None:
    if type(count) is not int or count < 1:
        raise ValueError(f"{source} count must be a positive integer")


def _order_from(decision: Any, ticker: str) -> Dict[str, Any]:
    if not isinstance(decision, dict):
        raise ValueError(f"decide() returned {type(decision).__name__} for {ticker}; return a dict or None")
    side = str(decision.get("side", "")).lower()
    if side not in ("yes", "no"):
        raise ValueError(f"decide() returned side={decision.get('side')!r} for {ticker}; use 'yes' or 'no'")
    try:
        est = float(decision["est_prob"])
    except (KeyError, TypeError, ValueError, OverflowError):
        raise ValueError(f"decide() must return a numeric est_prob for {ticker}") from None
    if isinstance(decision["est_prob"], bool) or not 0.0 <= est <= 1.0:
        raise ValueError(f"decide() returned est_prob={est} for {ticker}; it must be between 0 and 1")
    count = decision.get("count")
    if count is not None:
        _validate_count(count, "decide()")
    price = decision.get("price")
    if price is not None and (
        type(price) not in (int, float) or not 0.01 <= price <= 0.99 or round(price, 2) != price
    ):
        raise ValueError("decide() price must be a whole-cent dollar limit from 0.01 to 0.99")
    return {"side": side, "est_prob": est, "price": price,
            "count": count, "rationale": str(decision.get("rationale", ""))}


_OUTCOME_FIELDS = frozenset(
    {"result", "outcome", "yes_value", "settled_ts", "settlement_ts",
     "settlement_value", "settlement_value_dollars"}
)


def _decision_input(row: dict) -> dict:
    """Isolate a rule from exchange state and common fields added by outcome joins."""
    return deepcopy({key: value for key, value in row.items() if key not in _OUTCOME_FIELDS})


def _closed(row: Dict[str, Any], now) -> bool:
    """True if the row's close time has passed. An unreadable close time is not a reason to skip."""
    try:
        return parse_ts(row["close"]) <= now
    except (KeyError, TypeError, ValueError):
        return False


async def replay(
    days: Iterable[Tuple[Any, List[Dict[str, Any]]]],
    decide: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]],
    outcomes: Optional[Dict[str, Dict[str, Any]]] = None,
    cash: float = 1000.0,
    count: int = 10,
    max_orders_per_day: int = 20,
    max_position_pct: float = 0.10,
    workdir: Optional[str] = None,
    on_day: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> ReplayResult:
    """Run ``decide`` over ``days`` (an iterable of ``(timestamp, rows)``).

    ``outcomes`` maps a ticker to ``{"yes_value": 0..1, "settled_ts": iso}``.
    A position with no outcome stays open and is left out of the settled P&L.
    ``max_orders_per_day`` caps fills; refused and unfilled orders do not count.
    Governor state and the decision journal are written under ``workdir``
    (a temporary folder by default), never under ``data/runtime``.
    """
    _validate_count(count, "replay()")
    outcomes = outcomes or {}
    if workdir is None:
        tmp = tempfile.TemporaryDirectory(prefix="kalshi-replay-")
        try:
            return await replay(days, decide, outcomes, cash, count, max_orders_per_day,
                                max_position_pct, tmp.name, on_day)
        finally:
            tmp.cleanup()

    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    ex = SimExchange(cash=cash)
    gov = RiskGovernor(
        kalshi_client=ex,
        state_path=str(work / "risk_governor_state.json"),
        halt_flag_path=str(work / "TRADING_HALTED"),
        clock=lambda: ex.now,
    )
    journal = str(work / "decision_journal.jsonl")
    policy = str(work / "edge_policy.json")
    result = ReplayResult(start_cash=cash)

    result.equity_curve.append(("start", cash))
    for now, rows in days:
        # Open the governor's day on yesterday's closing equity, then apply today's
        # prices: an overnight fall counts against the daily-loss limit, as it does live.
        at = parse_ts(now)
        if ex.now is not None and at <= ex.now:
            raise ValueError("Replay snapshots must be in strictly chronological order")
        ex.now = at
        await gov.check()
        ex.load_day(now, rows)
        settled = ex.settle(outcomes)
        verdict = await gov.check()
        day = {"date": ex.now.strftime("%Y-%m-%d"), "settled": settled, "bought": [],
               "halted": verdict.halted, "reasons": list(verdict.reasons)}
        result.days += 1
        if verdict.halted:
            result.halted_days += 1
        else:
            for ticker, row in ex.markets.items():      # one row per ticker: the one a fill uses
                if len(day["bought"]) >= max_orders_per_day:
                    break
                if ticker in ex.positions or _closed(row, ex.now):
                    continue
                known = outcomes.get(ticker)
                if known and parse_ts(known["settled_ts"]) <= ex.now:
                    continue        # already settled: buying it would use the future
                decision = decide(_decision_input(row))
                if decision is None:
                    continue
                order = _order_from(decision, ticker)
                res = await place_guarded_order(
                    # This replay never carries an unfilled remainder. The IOC
                    # simulation still respects an explicitly supplied limit.
                    ex, ticker=ticker, side=order["side"], type_="market",
                    count=count if order["count"] is None else order["count"],
                    price=order["price"], est_prob=order["est_prob"], rationale=order["rationale"],
                    category=row.get("cat", ""), governor=gov, max_position_pct=max_position_pct,
                    dry=False, journal_path=journal, policy_path=policy,
                )
                if not res.get("ok"):
                    reason = str(res.get("reason", "refused")).split("(")[0].strip()
                    result.refused[reason] += 1
                    if reason == "governor_halted":
                        day["halted"], day["reasons"] = True, res["governor"]["reasons"]
                        result.halted_days += 1
                        break
                    continue
                if not res.get("fill_count"):
                    result.refused["no_fill"] += 1
                    continue
                held = ex.positions[ticker]
                entry = {"date": day["date"], "ticker": ticker, "side": order["side"],
                         "count": held["count"], "price": held["cost_cents"] / held["count"] / 100.0,
                         "est_prob": order["est_prob"], "category": row.get("cat", "")}
                day["bought"].append(entry)
                result.entries.append(entry)
        day["equity"] = ex.equity_cents() / 100.0
        day["cash"] = ex.cash_cents / 100.0
        day["open"] = len(ex.positions)
        result.equity_curve.append((day["date"], day["equity"]))
        if on_day:
            on_day(deepcopy(day))

    ex.settle(outcomes, final=True)
    est_by_ticker = {e["ticker"]: e["est_prob"] for e in result.entries}
    for trade in ex.closed:
        trade["est_prob"] = est_by_ticker.get(trade["ticker"])
    result.trades = ex.closed
    result.open = [{"ticker": t, "side": p["side"], "count": p["count"],
                    "cost": p["cost_cents"] / 100.0, "mark": p["mark_cents"] / 100.0}
                   for t, p in ex.positions.items()]
    result.end_cash = ex.cash_cents / 100.0
    result.end_equity = ex.equity_cents() / 100.0
    result.equity_curve.append(("final", result.end_equity))
    result.fees = ex.fees_cents / 100.0
    return result


def max_drawdown_pct(curve: List[Tuple[str, float]]) -> float:
    peak, worst = 0.0, 0.0
    for _, equity in curve:
        peak = max(peak, equity)
        if peak > 0:
            worst = max(worst, (peak - equity) / peak)
    return round(worst * 100, 1)


def summarize(result: ReplayResult) -> Dict[str, Any]:
    """Plain numbers from a replay. Settled figures cover settled trades only."""
    settled = [t for t in result.trades if t["how"] == "settled"]
    pnl = sum(t["pnl"] for t in result.trades)
    out: Dict[str, Any] = {
        "days": result.days,
        "halted_days": result.halted_days,
        "fills": len(result.entries),
        "settled": len(settled),
        "open": len(result.open),
        "start_cash": round(result.start_cash, 2),
        "end_equity": round(result.end_equity, 2),
        "closed_pnl": round(pnl, 2),
        "fees": round(result.fees, 2),
        "open_cost": round(sum(p["cost"] for p in result.open), 2),
        "max_drawdown_pct": max_drawdown_pct(result.equity_curve),
        "refused": dict(result.refused),
        "enough_to_judge": len(settled) >= MIN_SETTLED_FOR_VERDICT,
    }
    if settled:
        wins = sum(1 for t in settled if t["won"])
        scored = [t for t in settled if t.get("est_prob") is not None]
        out["win_rate"] = round(wins / len(settled), 3)
        out["avg_price"] = round(sum(t["price"] for t in settled) / len(settled), 3)
        if scored:
            won = [1.0 if t["won"] else 0.0 for t in scored]
            out["brier_model"] = round(sum((t["est_prob"] - w) ** 2 for t, w in zip(scored, won)) / len(scored), 4)
            out["brier_book"] = round(sum((t["price"] - w) ** 2 for t, w in zip(scored, won)) / len(scored), 4)
        by_cat: Dict[str, Dict[str, Any]] = {}
        for t in settled:
            c = by_cat.setdefault(t["category"] or "(none)", {"n": 0, "wins": 0, "pnl": 0.0})
            c["n"] += 1
            c["wins"] += 1 if t["won"] else 0
            c["pnl"] = round(c["pnl"] + t["pnl"], 2)
        out["by_category"] = dict(sorted(by_cat.items(), key=lambda kv: -kv[1]["n"]))
    return out


def format_report(summary: Dict[str, Any], title: str = "Replay report") -> str:
    s = summary
    lines = [
        title,
        "=" * len(title),
        f"days {s['days']} (halted {s['halted_days']})   fills {s['fills']}   "
        f"settled {s['settled']}   still open {s['open']}",
        f"start ${s['start_cash']:,.2f}  ->  equity ${s['end_equity']:,.2f}   "
        f"closed P&L ${s['closed_pnl']:+,.2f}   fees ${s['fees']:,.2f}   "
        f"max drawdown {s['max_drawdown_pct']}%",
    ]
    if s["open"]:
        lines.append(f"open positions cost ${s['open_cost']:,.2f}; they are marked at the last bid "
                     "and are not in the closed P&L")
    if s["settled"]:
        lines.append(f"win rate {s['win_rate']:.1%} at an average entry price of {s['avg_price']:.2f}")
        if "brier_model" in s:
            better = "beats" if s["brier_model"] < s["brier_book"] else "does not beat"
            lines.append(f"Brier score: your est_prob {s['brier_model']:.4f} vs the entry price "
                         f"{s['brier_book']:.4f} (lower is better; yours {better} the book)")
        for cat, c in list(s["by_category"].items())[:6]:
            lines.append(f"  {cat[:24]:24s} n={c['n']:<4d} wins={c['wins']:<4d} P&L ${c['pnl']:+,.2f}")
    if s["refused"]:
        lines.append("orders refused by the guards: "
                     + ", ".join(f"{k} x{v}" for k, v in sorted(s["refused"].items())))
    if not s["enough_to_judge"]:
        lines.append(f"Only {s['settled']} settled trades: too few to judge "
                     f"(the report wants {MIN_SETTLED_FOR_VERDICT}).")
    lines += [
        "",
        "How to read this: one snapshot per market per step, full fill at that ask, taker fee",
        "on every fill, no book depth, no orders that rest. Real fills will be worse.",
    ]
    return "\n".join(lines)
