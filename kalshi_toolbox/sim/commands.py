"""The ``demo`` and ``backtest`` commands behind ``cli.py``."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from kalshi_toolbox.sim.replay import format_report, replay, summarize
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


def run_demo(days: int = 30, seed: int = 6, quiet: bool = False, out=print) -> Dict[str, Any]:
    """Two replays on generated markets. Needs no keys and touches no account."""
    snapshots, outcomes = demo_days(seed=seed, n_days=days)
    show = None if quiet else (lambda d: out(_day_line(d)))

    out("Demo: generated markets, no keys, no real orders.\n")
    out("1) A bot whose model is better than the price")
    good = asyncio.run(replay(snapshots, demo_decide, outcomes, on_day=show))
    out("\n" + format_report(summarize(good), "Result") + "\n")

    out("2) A reckless bot: YES on everything, 100,000 contracts an order")
    bad = asyncio.run(replay(snapshots, reckless_decide, outcomes, on_day=show))
    summary = summarize(bad)
    out("\n" + format_report(summary, "Result") + "\n")
    out(f"The guards cut every order to 10% of equity and blocked new buys on "
        f"{summary['halted_days']} of {summary['days']} days. They do not sell what a bot "
        f"already holds, so its drawdown still reached {summary['max_drawdown_pct']}%.")
    out("Try another --seed: over 30 days a bot with a real edge can lose and a reckless one can win.")
    out("Both bots are one `decide` function. Write yours: examples/06_custom_bot.py "
        "(live) and examples/07_backtest_strategy.py (replay).")
    return {"good": summarize(good), "reckless": summary}


def load_decide(path: str) -> Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """The ``decide`` function from a strategy file."""
    file = Path(path)
    if not file.is_file():
        raise SystemExit(f"strategy file not found: {path}")
    spec = importlib.util.spec_from_file_location(f"strategy_{file.stem}", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    decide = getattr(module, "decide", None)
    if not callable(decide):
        raise SystemExit(f"{path} has no decide(market) function")
    return decide


def prefilter(files: List[Path], decide, log=None) -> List[Tuple[Any, List[Dict[str, Any]]]]:
    """Read every snapshot once and keep only the rows a replay can need: rows
    ``decide`` acts on, plus later rows of those tickers (they price open positions)."""
    from kalshi_toolbox.data.corpus import read_day

    seen: set = set()
    days = []
    for n, path in enumerate(files, 1):
        try:
            now, rows = read_day(path)
        except (OSError, EOFError, ValueError, zlib.error) as e:
            # A damaged file is a gap, like a day with no capture. Never guess its contents.
            if log:
                log(f"  skipped {path.name}: unreadable ({type(e).__name__})")
            continue
        kept = []
        for row in rows:
            ticker = row.get("ticker")
            if ticker in seen:
                kept.append(row)
            elif decide(row) is not None:
                seen.add(ticker)
                kept.append(row)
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
                 out=print, log=None) -> int:
    from kalshi_toolbox.data.corpus import corpus_files
    from kalshi_toolbox.data.outcomes import OUTCOMES_FILE, load_outcomes, save_outcomes

    log = log or (lambda msg: print(msg, file=sys.stderr))
    decide = load_decide(strategy)
    files = corpus_files(corpus_dir, start, end)
    if not files:
        out(f"No snapshots in {corpus_dir}. Capture one a day with "
            "`python -m kalshi_toolbox.data.corpus`; a backtest needs days of them.")
        return 1
    outcomes_file = Path(outcomes_path) if outcomes_path else Path(corpus_dir) / OUTCOMES_FILE
    outcomes = load_outcomes(outcomes_file)

    log(f"Reading {len(files)} snapshots from {corpus_dir} ...")
    days = prefilter(files, decide, log)

    def run():
        return asyncio.run(replay(days, decide, outcomes, cash=cash, count=count,
                                  max_orders_per_day=max_orders_per_day))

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
        except Exception as e:  # no keys, no network: report what we have
            log(f"Could not fetch outcomes ({e}). Positions without one stay open.")
            break
        log(f"Fetched outcomes: {len(new)} of {len(need)} open markets have settled.")
        if not new:
            break
        save_outcomes(outcomes_file, new)
        outcomes.update(new)
    else:
        result = run()

    summary = summarize(result)
    summary["snapshots"] = len(days)
    summary["unreadable_snapshots"] = len(files) - len(days)
    summary["first_snapshot"], summary["last_snapshot"] = files[0].name, files[-1].name
    if as_json:
        out(json.dumps({"summary": summary, "trades": result.trades, "open": result.open}, indent=1))
    else:
        out(format_report(summary, f"Backtest: {Path(strategy).name}, "
                                   f"{len(days)} daily snapshots"))
        if len(days) < len(files):
            out(f"{len(files) - len(days)} snapshot file(s) could not be read and were skipped.")
    return 0
