"""The ``demo`` and ``backtest`` commands behind ``cli.py``."""
from __future__ import annotations

import asyncio
import json
import math
import runpy
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from kalshi_toolbox.sim.exchange import closed_at, parse_ts
from kalshi_toolbox.sim.replay import _decision_input, _order_from, format_report, replay, summarize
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
    out(f"The guards capped each order including estimated fees at 10% of equity and blocked new buys on "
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
    if file.suffix != ".py":
        raise SystemExit("Choose a trusted Python source file ending in .py")
    # Read the script itself, even after a same-second edit of the same length.
    # A strategy is executable user code, never a downloaded rule or sandbox.
    decide = runpy.run_path(str(file), run_name=f"strategy_{file.stem}").get("decide")
    if not callable(decide):
        raise SystemExit(f"{path} has no decide(market) function")
    return decide


def _read_files(files, log):
    from kalshi_toolbox.data.corpus import read_day

    for n, path in enumerate(files, 1):
        try:
            now, rows = read_day(path)
            if not rows:
                raise ValueError("Empty snapshot")
        except (OSError, EOFError, ValueError, zlib.error) as exc:
            if log:
                log(f"  skipped {path.name}: unreadable ({type(exc).__name__})")
            continue
        if log:
            log(f"  read {n}/{len(files)} {path.name} · {len(rows):,} markets")
        yield path.name, now, rows


@dataclass
class _Prepared:
    days: list
    orders: list[dict]
    names: list[str]
    calls: int = 0


def _prepare(snapshots, rules) -> _Prepared:
    """Record proposals before portfolio replay or outcome refreshes.

    Each rule gets the same chronological observations. Retain rows that can
    price an open position, even on days with no new proposal.
    """
    prepared = _Prepared([], [{} for _ in rules], [])
    seen = set()
    for name, now, rows in snapshots:
        if prepared.days and now <= prepared.days[-1][0]:
            raise ValueError("Corpus snapshots must be in strictly chronological order")
        # Match SimExchange.load_day. The last quote wins. Check all observation
        # times before showing any part of this snapshot to either strategy.
        daily = {}
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("ticker"), str) or not row["ticker"]:
                raise ValueError("Invalid corpus row or missing ticker")
            if row.get("ts") and parse_ts(row["ts"]) != now:
                raise ValueError("Mixed capture timestamps in one snapshot")
            daily[row["ticker"]] = row if row.get("ts") else {**row, "ts": now.isoformat()}
        kept = []
        for ticker, row in daily.items():
            if not closed_at(row, now):
                prepared.calls += 1
                for decide, signals in zip(rules, prepared.orders):
                    signal = decide(_decision_input(row))
                    if signal is not None:
                        # Validate and copy now. A model may reuse a mutable dict.
                        signals[row["ts"], ticker] = _order_from(signal, ticker)
                        seen.add(ticker)
            if ticker in seen:
                kept.append(row)
        prepared.days.append((now, kept))
        prepared.names.append(name)
    return prepared


def prefilter(files: List[Path], decide, log=None) -> List[Tuple[Any, List[Dict[str, Any]]]]:
    """Keep the observations needed for entries and marking open positions."""
    return _prepare(_read_files(files, log), [decide]).days


async def _fetch(tickers: List[str]) -> Dict[str, Dict[str, Any]]:
    from kalshi_toolbox.clients.kalshi_client import KalshiClient
    from kalshi_toolbox.data.outcomes import fetch_outcomes

    client = KalshiClient()
    try:
        return await fetch_outcomes(client, tickers)
    finally:
        await client.close()


def _report(result, prepared, signals, unreadable):
    summary = summarize(result)
    summary.update(
        snapshots=len(prepared.days),
        strategy_calls=prepared.calls,
        proposals=len(signals),
        unreadable_snapshots=unreadable,
        first_snapshot=prepared.names[0],
        last_snapshot=prepared.names[-1],
    )
    return {"summary": summary, "trades": result.trades, "open": result.open}


def run_backtest(strategy: str, corpus_dir: str = "data/corpus", outcomes_path: Optional[str] = None,
                 start: str = "", end: str = "", cash: float = 1000.0, count: int = 10,
                 max_orders_per_day: int = 20, fetch: bool = True, as_json: bool = False,
                 out=print, log=None, *, demo: bool = False, seed: Optional[int] = None,
                 compare: Optional[str] = None) -> int:
    """Compare trusted Python strategies against one set of observations and payouts."""
    from kalshi_toolbox.data.corpus import corpus_files
    from kalshi_toolbox.data.outcomes import OUTCOMES_FILE, load_outcomes, save_outcomes

    log = log or (lambda msg: print(msg, file=sys.stderr))
    if (type(count) is not int or count < 1
            or type(max_orders_per_day) is not int or max_orders_per_day < 1
            or type(cash) not in (float, int) or not math.isfinite(cash) or cash < 0.01):
        log("Use positive whole counts and at least one cent of finite starting cash.")
        return 2
    if demo and (start or end or outcomes_path or corpus_dir != "data/corpus"):
        log("Choose --demo or a local corpus, date range and outcome cache.")
        return 2
    if not demo and seed is not None:
        log("Use --seed only with --demo.")
        return 2

    if demo:
        seed = 6 if seed is None else seed
        generated, outcomes = demo_days(seed=seed)
        snapshots = ((now.isoformat(), now, rows) for now, rows in generated)
        total = len(generated)
        fetch = False
    else:
        files = corpus_files(corpus_dir, start, end)
        if not files:
            (log if as_json else out)(
                "No snapshots. Try --demo or capture daily data with "
                "python -m kalshi_toolbox.data.corpus."
            )
            return 1
        outcomes_file = Path(outcomes_path) if outcomes_path else Path(corpus_dir) / OUTCOMES_FILE
        outcomes = load_outcomes(outcomes_file)
        snapshots = _read_files(files, log)
        total = len(files)

    paths = [strategy] if compare is None else [strategy, compare]
    prepared = _prepare(snapshots, [load_decide(path) for path in paths])
    if not prepared.days:
        log("No readable snapshots. Check the corpus before running this backtest.")
        return 1

    def run(signals):
        def saved(row):
            return signals.get((row["ts"], row["ticker"]))

        return asyncio.run(replay(prepared.days, saved, outcomes, cash=cash, count=count,
                                  max_orders_per_day=max_orders_per_day))

    # A settlement can free cash and expose another entry. Refresh the union
    # once per pass, then replay both with the same outcome set and fresh risk state.
    tried = set()
    for n in range(MAX_OUTCOME_PASSES + 1):
        results = [run(signals) for signals in prepared.orders]
        need = sorted({p["ticker"] for r in results for p in r.open} - tried)
        if not fetch or not need or n == MAX_OUTCOME_PASSES:
            break
        tried.update(need)
        try:
            new = asyncio.run(_fetch(need))
        except Exception as exc:
            log(f"Could not fetch outcomes ({type(exc).__name__}). Missing positions stay open.")
            break
        log(f"Fetched outcomes for {len(new)} of {len(need)} open markets.")
        if not new:
            break
        save_outcomes(outcomes_file, new)
        outcomes.update(new)

    unreadable = total - len(prepared.days)
    reports = [_report(result, prepared, signals, unreadable)
               for result, signals in zip(results, prepared.orders)]
    output = {**reports[0], "source": "fictional" if demo else "corpus"}
    if demo:
        output["seed"] = seed
    if compare is not None:
        output["comparison"] = reports[1]
        output["difference"] = None
        if not unreadable and not any(r.open for r in results):
            a, b = (report["summary"]["closed_pnl"] for report in reports)
            output["difference"] = round(a - b, 2)
    if as_json:
        out(json.dumps(output, indent=1, allow_nan=False))
    else:
        if demo:
            out(f"Fictional markets · seed {seed} · simulated fills")
        for label, path, report in zip("AB", paths, reports):
            prefix = "Backtest" if compare is None else f"Backtest {label}"
            title = f"{prefix}: {Path(path).name}, {len(prepared.days)} daily snapshots"
            out(format_report(report["summary"], title))
            out(f"{prepared.calls} rule calls · {report['summary']['proposals']} proposals")
        if unreadable:
            out(f"{unreadable} snapshot file(s) could not be read and were skipped.")
        if compare is not None:
            difference = output["difference"]
            out("A minus B withheld. Check open positions and unreadable snapshots."
                if difference is None else f"A minus B after trading fees  ${difference:+,.2f}")
    return 0
