"""The ``demo`` and ``backtest`` commands behind ``cli.py``."""
from __future__ import annotations

import asyncio
import json
import runpy
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from kalshi_toolbox.data.snapshot import SnapshotError, date_bound as _date_bound
from kalshi_toolbox.sim.replay import (
    PRICE_HELP, InvalidReplayDecision, InvalidReplayLimit, _order_from,
    format_report, replay, summarize, validate_settings,
)
from kalshi_toolbox.sim.evidence import assess_coverage
from kalshi_toolbox.sim.synthetic import demo_days, demo_decide

MAX_OUTCOME_PASSES = 6


def _day_line(day: Dict[str, Any]) -> str:
    line = (f"  {day['date']}  equity ${day['equity']:>9,.2f}  cash ${day['cash']:>9,.2f}  "
            f"open {day['open']:>2d}  bought {len(day['bought']):>2d}  settled {len(day['settled']):>2d}")
    if day["halted"]:
        line += "  HALTED: " + "; ".join(day["reasons"])
    return line


def reckless_decide(market: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Buy YES on everything, far too large, and claim to be certain."""
    return {"side": "yes", "est_prob": 0.99, "count": 100000, "rationale": "demo: reckless"}


def run_demo(days: int = 30, seed: int = 6, quiet: bool = False, out=print,
             html: str | None = None) -> Dict[str, Any]:
    """Two replays on generated markets. Needs no keys and touches no account."""
    if days <= 0:
        raise SystemExit("--days must be positive")
    snapshots, outcomes = demo_days(seed=seed, n_days=days)
    show = None if quiet else (lambda d: out(_day_line(d)))

    out("Demo: generated markets, no keys, no real orders.\n")
    out("1) A bot with access to a noisy estimate of the generated probability")
    good = asyncio.run(replay(snapshots, demo_decide, outcomes, on_day=show))
    good_summary = summarize(good)
    out("\n" + format_report(good_summary, "Result") + "\n")

    out("2) A reckless bot: YES on everything, 100,000 contracts an order")
    bad = asyncio.run(replay(snapshots, reckless_decide, outcomes, on_day=show))
    summary = summarize(bad)
    out("\n" + format_report(summary, "Result") + "\n")
    out(f"The guards cut every order to 10% of equity and blocked new buys on "
        f"{summary['halted_days']} of {summary['days']} days. They do not sell what a bot "
        f"already holds, so its drawdown still reached {summary['max_drawdown_pct']}%.")
    out("Change --seed to see how much outcomes vary. This is a simulation.")
    out("Start with examples/07_backtest_strategy.py for replay. "
        "See examples/06_custom_bot.py for a separate dry-run example.")
    if html:
        from kalshi_toolbox.sim.review import write_review
        write_review(html, [(good, good_summary), (bad, summary)], seed=seed)
        out(f"Offline demo saved to {html}")
    return {"good": good_summary, "reckless": summary}


def load_decide(path: str) -> Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """The ``decide`` function from a strategy file."""
    file = Path(path)
    if not file.is_file():
        raise SystemExit(f"strategy file not found: {path}")
    # Read the selected source on every run. A same-size edit within one second
    # can otherwise hit a stale timestamp-based .pyc and test the old strategy.
    if file.suffix.lower() != ".py":
        raise SystemExit("Choose a trusted Python strategy file with a .py extension")
    module = runpy.run_path(str(file), run_name=f"strategy_{file.stem}")
    decide = module.get("decide")
    if not callable(decide):
        raise SystemExit(f"{path} has no decide(market) function")
    return decide


def prefilter(files: List[Path], decide, log=None) -> List[Tuple[Any, List[Dict[str, Any]]]]:
    """Freeze one decision per ticker per snapshot, before outcome lookups.

    Retain subsequent marks even if the strategy passes on a later day. A
    replay after a cache refresh must use the exact same decisions.
    """
    from kalshi_toolbox.data.quality import read_checked_day

    parents = {}
    seen: set = set()
    days = []
    for n, path in enumerate(files, 1):
        try:
            capture = read_checked_day(path, parents)
            now, rows = capture.at, capture.rows
        except SnapshotError as error:
            if log:
                label = path.name if str(error) != "filename" else "misnamed capture"
                log(f"  skipped {label} ({error})")
            continue
        if days and now <= days[-1][0]:
            raise ValueError("Snapshot times must be strictly increasing")
        kept = []
        # Only identical duplicates can collapse. Never let a strategy change the fill price.
        for row in rows:
            ticker = row["ticker"]
            decision = decide(dict(row))
            if decision is not None:
                # Freeze values now, including rows later skipped by order caps.
                decision = _order_from(decision)
                seen.add(ticker)
            if ticker in seen:
                kept.append(dict(row, _replay_decision=decision))
        days.append((now, kept))
        if log:
            log(f"  read {n}/{len(files)} {path.name}: {len(rows):,} markets, {len(kept):,} kept")
    return days


async def _fetch(tickers: List[str]) -> Dict[str, Dict[str, Any]]:
    from kalshi_toolbox.clients.kalshi_client import KalshiClient
    from kalshi_toolbox.data.outcomes import fetch_outcomes

    client = KalshiClient()
    try:
        return await fetch_outcomes(client, tickers)
    finally:
        await client.close()


def run_backtest(strategy: str, corpus_dir: str = "data/corpus", outcomes_path: Optional[str] = None,
                 start: str = "", end: str = "", cash: float = 1000.0, count: int = 10,
                 max_orders_per_day: int = 20, fetch: bool = True, as_json: bool = False,
                 out=print, log=None, html: str | None = None, require_depth: bool = False) -> int:
    from kalshi_toolbox.data.corpus import corpus_files
    from kalshi_toolbox.data.outcomes import OUTCOMES_FILE, load_outcomes, save_outcomes

    log = log or (lambda msg: print(msg, file=sys.stderr))
    try:
        first = _date_bound(start)
        last = _date_bound(end)
        if first and last and last < first:
            raise ValueError
    except ValueError:
        out("Use valid inclusive YYYYMMDD dates with start on or before end.")
        return 1
    try:
        cash = validate_settings(cash, count, max_orders_per_day, require_depth)
    except ValueError as error:
        out(str(error))
        return 1
    decide = load_decide(strategy)
    files = corpus_files(corpus_dir, start, end)
    if not files:
        out(f"No snapshots in {corpus_dir}. Capture one a day with "
            "`python -m kalshi_toolbox.data.corpus`; a backtest needs days of them.")
        return 1
    outcomes_file = Path(outcomes_path) if outcomes_path else Path(corpus_dir) / OUTCOMES_FILE
    invalid = []
    try:
        outcomes = load_outcomes(outcomes_file, invalid=invalid)
    except (ValueError, OSError):
        out("Outcome cache is unreadable or contains conflicting settlements. Reconcile a copy.")
        return 1

    log(f"Reading {len(files)} snapshots from {corpus_dir} ...")
    try:
        days = prefilter(files, decide, log)
    except InvalidReplayLimit:
        out(json.dumps({"error": "price"}) if as_json else PRICE_HELP)
        return 1
    except InvalidReplayDecision:
        out(json.dumps({"error": "decision"}) if as_json else
            "Check decide() side, est_prob and count. Return None to skip a market.")
        return 1
    if not days:
        out("No readable snapshots. Check the corpus before evaluating a strategy.")
        return 1

    def run():
        return asyncio.run(replay(days, lambda row: row["_replay_decision"], outcomes,
                                  cash=cash, count=count,
                                  max_orders_per_day=max_orders_per_day, require_depth=require_depth))

    # A settled position frees cash, which can open new positions that need their own
    # outcomes. Repeat until nothing is missing; the report always comes from a replay
    # that ran after the last fetch.
    tried: set = set()
    for _ in range(MAX_OUTCOME_PASSES):
        result = run()
        need = [p["ticker"] for p in result.open if p["ticker"] not in tried]
        if not fetch or not need:
            break
        tried.update(need)
        try:
            new = asyncio.run(_fetch(need))
        except Exception:  # Transport errors may contain query parameters.
            log("Could not fetch outcomes. Positions without one stay open.")
            break
        log(f"Fetched outcomes: {len(new)} of {len(need)} open markets have settled.")
        if not new:
            break
        try:
            save_outcomes(outcomes_file, new)
        except (ValueError, OSError):
            out("Could not safely append outcomes. Reconcile the cache before retrying.")
            return 1
        outcomes.update(new)
    else:
        result = run()

    summary = summarize(result)
    summary["snapshots"] = len(days)
    summary["unreadable_snapshots"] = len(files) - len(days)
    dates = {ts.date() for ts, _ in days}
    summary["invalid_outcomes"] = len(invalid)
    summary["window_days"] = ((last or max(dates)) - (first or min(dates))).days + 1
    summary["missing_days"] = summary["window_days"] - len(dates)
    assess_coverage(summary)
    summary["first_utc_date"] = min(dates).isoformat()
    summary["last_utc_date"] = max(dates).isoformat()
    summary["first_snapshot"] = f"markets_{min(dates):%Y%m%d}.jsonl.gz"
    summary["last_snapshot"] = f"markets_{max(dates):%Y%m%d}.jsonl.gz"
    if html:
        from kalshi_toolbox.sim.review import write_review
        write_review(html, [(result, summary)])
        log(f"Private offline backtest saved to {html}")
    if as_json:
        out(json.dumps({"summary": summary, "trades": result.trades, "open": result.open}, indent=1))
    else:
        out(format_report(summary, f"Backtest: {Path(strategy).name}, "
                                   f"{len(days)} daily snapshots"))
        if len(days) < len(files):
            out(f"{len(files) - len(days)} snapshot file(s) could not be read and were skipped.")
        if summary["missing_days"]:
            out(f"{summary['missing_days']} calendar days lack captures in the "
                f"{summary['window_days']}-day evaluation window.")
        if invalid:
            out(f"{len(invalid)} invalid records in the outcome cache. Check the original data.")
    return 0
