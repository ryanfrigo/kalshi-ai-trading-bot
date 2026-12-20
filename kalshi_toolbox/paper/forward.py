"""Record one pre-close paper cohort, then settle just the frozen simulated fills.

No source code, callbacks, order clients or model responses are loaded by score().
The caller keeps the returned SHA-256 separately. A local digest detects changes
against that copy. It cannot establish when the data existed or who made it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Iterable

from kalshi_toolbox.paper import records
from kalshi_toolbox.paper.forecasts import Forecast, RequestLog, collect, validate_ticker
from kalshi_toolbox.paper.strategy import Strategy
from kalshi_toolbox.paper.study import (
    MICROS_PER_CENT, Limits, Outcome, Report, Snapshot, _evaluate, _freeze, _round_up,
    _validate, differences,
)
from kalshi_toolbox.utils.usage_files import open_record, sync_directory
from kalshi_toolbox.workbench import Rule, fee

_MAX_BYTES = 16 * 1024 * 1024


def _check(condition, message="Invalid paper receipt"):
    if not condition:
        raise ValueError(message)


def _clock(simulated_at):
    if simulated_at is None:
        return datetime.now(timezone.utc)
    _check(isinstance(simulated_at, datetime) and simulated_at.utcoffset() is not None,
           "Use a timezone-aware simulation clock")
    return simulated_at


def _encode(data):
    return (json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _store(path, data):
    _check(len(data) <= _MAX_BYTES, "Paper receipt exceeds 16 MiB")
    try:
        with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(path.parent)
    except OSError:
        raise ValueError("Could not create a new private paper receipt. Check the destination.") from None


def _positions(report: Report) -> dict:
    # With all settlements still in the future, by_event contains charges only.
    fills = [
        {key: row[key] for key in ("ticker", "side", "filled", "price_cents", "fee_cents")}
        for row in report.rows if row["filled"]
    ]
    return {
        "fills": fills,
        "costs": {k: -v for k, v in report._by_event.items()},
        "decisions_sha256": _digest(_encode(report.rows)),
    }


def _cohort(books, when):
    markets = {}
    for row in books:
        _check(row.at <= when < row.close, "Record after all observations and before every close")
        item = {"event": row.event, "close": row.close.astimezone(timezone.utc).isoformat()}
        _check(markets.setdefault(row.ticker, item) == item, "Inconsistent event or close")
    return markets


def freeze(
    path: Path, books: Iterable[Snapshot], forecasts: Iterable[Forecast] = (), *,
    rule: Rule | Strategy, other: Rule | Strategy | None = None,
    other_forecasts: Iterable[Forecast] | None = None, limits: Limits = Limits(),
    simulated_at: datetime | None = None,
) -> dict:
    """Commit paper fills and costs once. An injected clock always marks a fictional run."""
    path = Path(path)
    _check(not path.exists() and not path.is_symlink(), "Choose a new receipt file")
    books = list(books)
    when = _clock(simulated_at)
    markets = _cohort(books, when)
    source = collect(forecasts)
    inputs = {"A": (rule, source)}
    if other is not None:
        inputs["B"] = (other, source if other_forecasts is None else collect(other_forecasts))
    else:
        _check(other_forecasts is None, "A second forecast source needs a second rule")

    for candidate, answers in inputs.values():
        _check(isinstance(candidate, (Rule, Strategy)), "Expected a rule or trusted strategy")
        _validate(books, answers, [])
        _check(all(f.at <= when for f in answers), "Forecast after the record time")
        if isinstance(answers, RequestLog):
            _check(all(r.at <= when for r in answers.attempts), "Request after the record time")
    for _, answers in inputs.values():
        if answers:
            _check(any(r.method == "forecast" and f is answers for r, f in inputs.values()),
                   "Only a forecast rule can use supplied estimates or charges")
    # Resolve a Python proposal once per eligible snapshot. Stresses reuse that proposal.
    plans = {name: (_freeze(r, books, f, limits), f) for name, (r, f) in inputs.items()}
    max_move = max(r.move for r, _ in plans.values())
    scenarios = []
    entries = {}
    for extra in range(min(2, 10 - max_move) + 1):
        row = {"extra_cents": extra}
        for name, (plan, answers) in plans.items():
            moved = replace(plan, move=plan.move + extra)
            report = _evaluate(books, answers, [], moved, limits)
            row[name] = _positions(report)
            if extra == 0:
                entries[name] = {key: report.summary[key] for key in (
                    "trades", "contracts", "open_at_cost_cents", "fees_cents",
                    "forecast_cost_cents", "reasons",
                )}
                entries[name]["forecast_cost_microusd"] = sum(row[name]["costs"].values())
        scenarios.append(row)

    recorded = _clock(simulated_at)
    _check(when <= recorded < min(b.close for b in books), "Recording clock reversed or market closed")
    header = {"mode": "paper", "version": 1, "recorded_at": recorded.astimezone(timezone.utc).isoformat(),
              "source": "fictional" if simulated_at is not None else "local"}
    payload = {**header, "limits": asdict(limits), "markets": markets,
               "moves": {name: r.move for name, (r, _) in plans.items()}, "scenarios": scenarios}
    data = _encode(payload)
    _store(path, data)
    return {**header, "sha256": _digest(data), "markets": len(markets), "entries": entries,
            "events": len({r.event for r in books}), "scenarios": len(scenarios)}


def _read(path, sha256):
    _check(isinstance(sha256, str) and re.fullmatch("[0-9a-f]{64}", sha256),
           "Provide the full SHA-256 from the original run")
    try:
        with open_record(Path(path)) as stream:
            data = stream.read(_MAX_BYTES + 1)
    except (OSError, ValueError):
        raise ValueError("Use a regular, readable paper receipt without links") from None
    _check(len(data) <= _MAX_BYTES and _digest(data) == sha256, "Paper receipt checksum mismatch")
    receipt = records._load(data)
    records._fields(receipt, "version", "mode", "source", "recorded_at", "limits",
                    "markets", "moves", "scenarios")
    _check(type(receipt["version"]) is int and receipt["version"] == 1 and receipt["mode"] == "paper")
    _check(receipt["source"] in ("fictional", "local"))
    records._fields(receipt["limits"], "cash", "per_order", "per_event", "forecast_age")
    return receipt


def _settle(state, markets, outcomes, limits):
    records._fields(state, "fills", "costs", "decisions_sha256")
    _check(isinstance(state["decisions_sha256"], str)
           and re.fullmatch("[0-9a-f]{64}", state["decisions_sha256"]))
    costs = state["costs"]
    _check(isinstance(costs, dict) and costs.keys() <= {item["event"] for item in markets.values()})
    _check(all(type(v) is int and v >= 0 for v in costs.values()))
    by_event = Counter({k: -v for k, v in costs.items()})
    micros = sum(costs.values())
    fills = state["fills"]
    _check(isinstance(fills, list))
    pnl = contracts = fees = 0
    reserved = Counter()
    seen = set()
    for lot in fills:
        records._fields(lot, "ticker", "side", "filled", "price_cents", "fee_cents")
        ticker = lot["ticker"]
        validate_ticker(ticker)
        _check(ticker in markets and ticker not in seen and lot["side"] in ("yes", "no"))
        seen.add(ticker)
        event = markets[ticker]["event"]
        n, price, charge = lot["filled"], lot["price_cents"], lot["fee_cents"]
        _check(type(charge) is int and charge == fee(n, price))
        basis = n * price + charge
        reserved[event] += basis
        _check(basis <= limits.per_order and reserved[event] <= limits.per_event)
        fees += charge
        contracts += n
        if ticker in outcomes:
            won = (lot["side"] == "yes") == outcomes[ticker].yes
            net = (100 * n if won else 0) - basis
            pnl += net
            by_event[event] += net * MICROS_PER_CENT
    _check(sum(reserved.values()) + _round_up(micros) <= limits.cash)
    if len(outcomes) != len(markets):
        return None
    total = pnl * MICROS_PER_CENT - micros
    best = max([0, *by_event.values()])
    return Report({
        "trades": len(seen), "contracts": contracts, "fees_cents": fees,
        "closed_pnl_cents": pnl, "forecast_cost_cents": _round_up(micros),
        "forecast_cost_microusd": micros, "net_microusd": total,
        "net_cents": total // MICROS_PER_CENT, "ending_cash_cents": limits.cash + total // MICROS_PER_CENT,
        "without_best_event_cents": (total - best) // MICROS_PER_CENT,
    }, [], dict(by_event))


def _score(receipt, outcomes, when):
    limits = Limits(**receipt["limits"])
    recorded = records._when(receipt["recorded_at"])
    _check(recorded <= when, "Recording time is in the future")
    markets = receipt["markets"]
    _check(isinstance(markets, dict) and markets)
    closes = {}
    for ticker, item in markets.items():
        validate_ticker(ticker)
        records._fields(item, "event", "close")
        validate_ticker(item["event"])
        closes[ticker] = records._when(item["close"])
        _check(recorded < closes[ticker])
    found = {}
    for payout in outcomes:
        _check(isinstance(payout, Outcome) and payout.ticker in markets and payout.ticker not in found,
               "Duplicate or unexpected outcome")
        _check(closes[payout.ticker] <= payout.at <= when, "Outcome before close or in the future")
        found[payout.ticker] = payout
    missing = len(markets) - len(found)
    report = {
        "mode": "paper", "source": receipt["source"], "recorded_at": receipt["recorded_at"],
        "markets": len(markets), "events": len({m["event"] for m in markets.values()}),
        "status": "pending" if missing else "complete", "missing": missing, "scenarios": [],
    }
    moves = receipt["moves"]
    _check(isinstance(moves, dict) and set(moves) in ({"A"}, {"A", "B"}))
    _check(all(type(n) is int and 0 <= n <= 10 for n in moves.values()))
    scenarios = receipt["scenarios"]
    _check(isinstance(scenarios, list) and len(scenarios) == min(2, 10 - max(moves.values())) + 1)
    for extra, item in enumerate(scenarios):
        records._fields(item, "extra_cents", *moves)
        _check(type(item["extra_cents"]) is int and item["extra_cents"] == extra)
        results = {k: _settle(item[k], markets, found, limits) for k in moves}
        if missing:
            continue
        row = {"extra_cents": extra, **{k: r.summary for k, r in results.items()}}
        if "B" in results:
            row.update(differences(results["A"], results["B"], stress=True))
            row["net_difference_microusd"] = row["A"]["net_microusd"] - row["B"]["net_microusd"]
        report["scenarios"].append(row)
    return report


def score(
    path: Path, sha256: str, outcomes: Iterable[Outcome], *, simulated_at: datetime | None = None,
) -> dict:
    """Reconcile the fixed cohort. No partial P&L, including for skipped markets."""
    try:
        receipt = _read(path, sha256)
        _check(simulated_at is None or receipt["source"] == "fictional",
               "Cannot use a simulated clock with local observations")
        return {**_score(receipt, outcomes, _clock(simulated_at)), "receipt_sha256": sha256}
    except (TypeError, OverflowError, RecursionError, UnicodeError, json.JSONDecodeError):
        raise ValueError("Invalid paper receipt") from None
