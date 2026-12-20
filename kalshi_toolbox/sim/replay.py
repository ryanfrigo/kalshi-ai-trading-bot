"""Replay a ``decide`` function through market snapshots, day by day.

Every order goes through ``place_guarded_order`` with a real ``RiskGovernor``,
so a replay obeys the same halt, position cap and cash cap as a live run.

A strategy is one function::

    def decide(market: dict) -> dict | None

``market`` is one snapshot row: ``ticker``, ``cat``, ``yes_ask``, ``yes_bid``,
``no_ask``, ``no_bid``, ``last``, ``vol24``, ``vol``, ``oi``, ``close``, ``ts``.
Return ``None`` to pass, or an order: ``{"side": "yes" | "no", "est_prob": p}``
with ``p`` your probability that the side wins. Optional keys: ``price``
(a whole-cent limit in dollars from 0.01 to 0.99, defaulting to the ask),
``count`` and ``rationale``.

Keep ``decide`` independent of future data. The CLI freezes decisions before
playing orders, including signals that the risk governor might later refuse.
"""
from __future__ import annotations

import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from kalshi_toolbox.agent.toolbelt import place_guarded_order
from kalshi_toolbox.data.outcomes import checked_outcome
from kalshi_toolbox.risk.risk_governor import RiskGovernor
from kalshi_toolbox.sim.evidence import (
    MIN_BINARY, MIN_GROUPS, assess_coverage, concentration, paired_scores,
)
from kalshi_toolbox.sim.exchange import SimExchange, parse_ts, starting_cash_cents
from kalshi_toolbox.sim.journal import ReplayJournal
from kalshi_toolbox.utils.balances import whole_cent_limit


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
    require_depth: bool = False
    depth_checked: int = 0
    depth_limited: int = 0
    depth_missing: int = 0
    # Additional observations keyed by the number of completed snapshots.
    # The original equity_curve remains directly comparable with older reports.
    settlement_points: list[tuple[int, float]] = field(default_factory=list)

    def curve_with_settlements(self) -> list[tuple[str, float]]:
        after = {}
        for snapshots, value in self.settlement_points:
            after.setdefault(snapshots, []).append(("settlement", value))
        curve = []
        for i, point in enumerate(self.equity_curve):
            curve.append(point)
            curve.extend(after.get(i, ()))
        return curve


PRICE_HELP = (
    "decide() price must be a whole-cent limit in dollars, from 0.01 to 0.99. "
    "Use 0.45 for 45 cents or omit price to use the ask."
)


class InvalidReplayDecision(ValueError):
    """A supplied decision could not be frozen for replay."""


class InvalidReplayLimit(InvalidReplayDecision):
    """The caller supplied a limit that the simulated order guard cannot accept."""


def _order_from(decision: Any) -> Dict[str, Any]:
    if not isinstance(decision, dict):
        raise InvalidReplayDecision("decide() must return a dict or None")
    raw_side = decision.get("side")
    if not isinstance(raw_side, str) or raw_side.lower() not in ("yes", "no"):
        raise InvalidReplayDecision("decide() side must be 'yes' or 'no'")
    side = raw_side.lower()
    try:
        raw_est = decision["est_prob"]
        est = float(raw_est)
    except (KeyError, TypeError, ValueError, OverflowError):
        raise InvalidReplayDecision("decide() must return a numeric est_prob") from None
    if isinstance(raw_est, bool) or not 0.0 <= est <= 1.0:
        raise InvalidReplayDecision("decide() est_prob must be between 0 and 1")
    n = decision.get("count")
    if n is not None and (type(n) is not int or n < 1):
        raise InvalidReplayDecision("decide() count must be a positive whole number")
    price = decision.get("price")
    # No integer dollar value fits. Reject it before converting large integers to text.
    if price is not None and (type(price) is int or whole_cent_limit(price) is None):
        raise InvalidReplayLimit(PRICE_HELP)
    return {"side": side, "est_prob": est, "price": price,
            "count": n, "rationale": str(decision.get("rationale", ""))}


def _closed(row: Dict[str, Any], now) -> bool:
    """Only take entries with an identifiable future close."""
    try:
        return parse_ts(row["close"]) <= now
    except (KeyError, TypeError, ValueError):
        return True


def validate_settings(cash, count, max_orders_per_day, require_depth) -> float:
    """Validate before any callbacks and use the exchange's exact starting amount."""
    if any(type(n) is not int or n < 1 for n in (count, max_orders_per_day)):
        raise ValueError("Counts and daily order limits must be positive whole numbers")
    if type(require_depth) is not bool:
        raise ValueError("require_depth must be a boolean")
    return starting_cash_cents(cash) / 100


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
    require_depth: bool = False,
) -> ReplayResult:
    """Run ``decide`` over ``days`` (an iterable of ``(timestamp, rows)``).

    ``outcomes`` maps a ticker to ``{"yes_value": 0..1, "settled_ts": iso}``.
    A position with no outcome stays open and is left out of the settled P&L.
    ``max_orders_per_day`` caps fills; refused and unfilled orders do not count.
    ``require_depth`` caps marketable orders at remaining whole contracts
    shown at the best quote. Missing or inconsistent sizes cannot fill.
    Governor state and the decision journal use a fresh ``workdir`` (temporary
    by default). Only a simulation halt or policy may already exist there.
    """
    cash = validate_settings(cash, count, max_orders_per_day, require_depth)
    if type(max_position_pct) not in (int, float) or not 0 < max_position_pct <= 1:
        raise ValueError("max_position_pct must be positive and at most 1")
    if outcomes is not None and not isinstance(outcomes, dict):
        raise ValueError("Expected outcomes keyed by ticker")
    if workdir is None:
        tmp = tempfile.TemporaryDirectory(prefix="kalshi-replay-")
        try:
            return await replay(days, decide, outcomes, cash, count, max_orders_per_day,
                                max_position_pct, tmp.name, on_day, require_depth)
        finally:
            tmp.cleanup()

    # Freeze a validated copy before callbacks can mutate caller-owned rows.
    outcomes = {ticker: checked_outcome(ticker, row) for ticker, row in (outcomes or {}).items()}
    journal = ReplayJournal(Path(workdir))
    work = journal.work
    ex = SimExchange(cash=cash, require_depth=require_depth)
    gov = RiskGovernor(
        kalshi_client=ex,
        state_path=str(work / "risk_governor_state.json"),
        halt_flag_path=str(work / "TRADING_HALTED"),
        clock=lambda: ex.now,
    )
    policy = str(work / "edge_policy.json")
    result = ReplayResult(start_cash=cash)

    result.equity_curve.append(("start", cash))
    for now, rows in days:
        # Open the governor's day on yesterday's closing equity, then apply today's
        # prices: an overnight fall counts against the daily-loss limit, as it does live.
        timestamp = parse_ts(now)
        if ex.now is not None and timestamp <= ex.now:
            raise ValueError("Snapshot times must be strictly increasing")
        ex.now = timestamp
        await gov.check()
        # A quote arriving now cannot mark the portfolio at an earlier payout.
        # The snapshot itself covers payouts at exactly the observation time.
        settled, points = ex.settle_with_equity(outcomes)
        result.settlement_points.extend(
            (result.days, cents / 100) for stamp, cents in points if stamp < timestamp
        )
        ex.load_day(now, rows)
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
                decision = decide(dict(row))
                if decision is None:
                    continue
                order = _order_from(decision)
                # Only this private, sequential SimExchange uses a one-request
                # staging journal. The guarded path still syncs before the
                # simulated fill. Archive each receipt in one run history.
                res = await place_guarded_order(
                    ex, ticker=ticker, side=order["side"], count=int(order["count"] or count),
                    price=order["price"], est_prob=order["est_prob"], rationale=order["rationale"],
                    category=row.get("cat", ""), governor=gov, max_position_pct=max_position_pct,
                    dry=False, journal_path=str(journal.pending), policy_path=policy,
                    submission_route="simulation",
                )
                journal.archive(res)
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
            on_day(day)

    _, points = ex.settle_with_equity(outcomes, final=True)
    # The last payout is already captured by the final equity point.
    result.settlement_points.extend((result.days, cents / 100) for _, cents in points[:-1])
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
    result.require_depth = ex.require_depth
    result.depth_checked = ex.depth_checked
    result.depth_limited = ex.depth_limited
    result.depth_missing = ex.depth_missing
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
    binary = [t for t in settled if t["won"] is not None]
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
        "max_drawdown_with_settlements_pct": max_drawdown_pct(result.curve_with_settlements()),
        "interim_settlements": len(result.settlement_points),
        "refused": dict(result.refused),
        "binary_settled": len(binary),
        "settled_contracts": sum(t["count"] for t in settled),
        "settled_fees": round(sum(t["fee"] for t in settled), 2),
        "require_depth": result.require_depth,
        "depth_checked": result.depth_checked,
        "depth_limited": result.depth_limited,
        "depth_missing": result.depth_missing,
        **concentration(result.trades),
        **paired_scores(settled),
    }
    assess_coverage(out)
    if binary:
        wins = sum(1 for t in binary if t["won"])
        out["win_rate"] = round(wins / len(binary), 3)
        out["avg_price"] = round(sum(t["price"] for t in binary) / len(binary), 3)
    if settled:
        by_cat: Dict[str, Dict[str, Any]] = {}
        for t in settled:
            c = by_cat.setdefault(t["category"] or "(none)", {"n": 0, "binary_settled": 0, "wins": 0, "pnl": 0.0})
            c["n"] += 1
            c["binary_settled"] += int(t["won"] is not None)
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
    if s.get("interim_settlements"):
        lines.append(
            f"Drawdown with interim payouts {s['max_drawdown_with_settlements_pct']}% "
            f"({s['interim_settlements']} additional observations using prior marks)"
        )
    if s["open"]:
        lines.append(f"open positions cost ${s['open_cost']:,.2f}; they are marked at the last bid "
                     "and are not in the closed P&L")
    if s["settled"] > s["binary_settled"]:
        lines.append(f"Excluded {s['settled'] - s['binary_settled']} scalar payouts from "
                     "binary scoring. Closed P&L includes them.")
    if s["binary_settled"]:
        lines.append(f"win rate {s['win_rate']:.1%} at an average entry price of {s['avg_price']:.2f}")
        if "brier_model" in s:
            lines.append(f"Brier score: model {s['brier_model']:.4f} vs entry price "
                         f"{s['brier_book']:.4f} (lower is better).")
    if s["settled"]:
        for cat, c in list(s["by_category"].items())[:6]:
            binary = c.get("binary_settled", c["n"])
            score = f"binary wins={c['wins']}/{binary}" if binary else "no binary outcomes"
            lines.append(f"  {cat[:24]:24s} n={c['n']:<4d} {score} P&L ${c['pnl']:+,.2f}")
    if s["refused"]:
        lines.append("orders refused by the guards: "
                     + ", ".join(f"{k} x{v}" for k, v in sorted(s["refused"].items())))
    if s["paired_n"]:
        lines.append(f"Brier gain per trade {s['brier_gain']:+.5f} · paired trades {s['paired_n']} "
                     f"· UTC entry days {s['entry_days']}")
    if s["brier_gain_per_event"] is not None:
        lines.append(f"Equal event weight {s['brier_gain_per_event']:+.5f} · events {s['paired_events']} "
                     f"· linked groups {s['paired_groups']} · pairs in largest group {s['largest_group_n']}")
        if s["brier_gain"] * s["brier_gain_per_event"] < 0:
            lines.append("The stronger forecast changes when each event gets one vote.")
    if s["unlinked_pairs"]:
        lines.append("Missing or inconsistent event IDs prevent a grouped comparison and interval.")
    if s["paired_n"] < MIN_BINARY or (s["paired_groups"] is not None and s["paired_groups"] < MIN_GROUPS):
        lines.append("Evidence groups are too few to judge. "
                     f"Minimum {MIN_BINARY} pairs and {MIN_GROUPS} groups linked by event or UTC entry day.")
    if s["interval_available"]:
        lo, hi = s["brier_gain_ci95"]
        lines.append(f"95% grouped bootstrap interval for gain per trade [{lo:+.5f}, {hi:+.5f}].")
    if s["coverage_flags"]:
        lines.append("Incomplete evidence · " + ", ".join(s["coverage_flags"]))
    if s["settled_contracts"]:
        stressed = s["closed_pnl"] - s["settled_contracts"] / 100
        lines.append(f"Closed P&L with 1 cent extra cost per settled contract: ${stressed:+,.2f} "
                     "(same fills).")
    if s["pnl_ex_best_day"] is not None:
        lines.append(f"Without the best UTC entry day, closed P&L was ${s['pnl_ex_best_day']:+,.2f}.")
    if s["pnl_ex_best_event"] is not None:
        lines.append(f"Without the best event, closed P&L was ${s['pnl_ex_best_event']:+,.2f}.")
    elif s["closed_events"] is None:
        lines.append("Event comparison unavailable because identifiers are missing or inconsistent.")
    lines.append("")
    if s["require_depth"]:
        lines.append(f"Displayed size required · {s['depth_checked']} orders checked, "
                     f"{s['depth_limited']} size-limited, {s['depth_missing']} with unusable data.")
    else:
        lines.append("Fills assume sufficient size at the snapshot ask.")
    lines.append("The taker fee is estimated. Queues and latency are omitted.")
    return "\n".join(lines)
