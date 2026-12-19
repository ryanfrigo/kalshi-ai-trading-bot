"""Settlement results for markets in the corpus, cached next to it.

A backtest needs to know how each market resolved. Kalshi serves recent markets
from ``/markets`` and older ones from ``/historical/markets``; this module asks
both, keeps what has settled, and appends it to ``outcomes.jsonl`` so each
ticker is only fetched once.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from kalshi_toolbox.utils.records import append_locked, writer_lock

OUTCOMES_FILE = "outcomes.jsonl"
LIVE_PATH = "/trade-api/v2/markets"
HISTORICAL_PATH = "/trade-api/v2/historical/markets"
SETTLED_STATUSES = ("finalized", "settled")


def _valid_time(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return stamp.tzinfo is not None
    except ValueError:
        return False


def _consistent(result, yes_value) -> bool:
    if not isinstance(result, str) or not 0 <= yes_value <= 1:
        return False
    return (result != "yes" or yes_value == 1) and (result != "no" or yes_value == 0)


def _insert(target: dict, ticker: str, outcome: dict) -> None:
    prior = target.get(ticker)
    if prior is not None:
        if (prior["yes_value"] != outcome["yes_value"]
                or datetime.fromisoformat(prior["settled_ts"]) != datetime.fromisoformat(outcome["settled_ts"])):
            raise ValueError("Conflicting payouts or settlement times for a market")
        return
    target[ticker] = outcome


def parse_outcome(market: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """``{"yes_value", "result", "settled_ts"}`` for a settled market, else None.

    ``yes_value`` is what one YES contract paid, in dollars: 1.0, 0.0, or a
    value in between for a market that settled at a fraction.
    """
    if not isinstance(market, dict) or market.get("status") not in SETTLED_STATUSES:
        return None
    settled_ts = market.get("settlement_ts")
    if not _valid_time(settled_ts):
        return None
    result = market.get("result") or ""
    raw = market.get("settlement_value_dollars")
    if isinstance(raw, bool):
        return None
    try:
        yes_value = float(raw) if raw not in (None, "") else {"yes": 1.0, "no": 0.0}[result]
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not _consistent(result, yes_value):
        return None
    return {"yes_value": yes_value, "result": result, "settled_ts": settled_ts}


def load_outcomes(path, *, invalid: list[int] | None = None) -> Dict[str, Dict[str, Any]]:
    """The cached outcomes, keyed by ticker. A missing file is an empty cache."""
    out: Dict[str, Dict[str, Any]] = {}
    p = Path(path)
    if not p.exists():
        return out
    for index, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:                    # a damaged or hand-edited line is dropped, never trusted
            row = json.loads(line)
            if isinstance(row["yes_value"], bool) or not _valid_time(row["settled_ts"]):
                raise ValueError
            yes_value = float(row["yes_value"])
            if (not isinstance(row["ticker"], str) or not row["ticker"].strip()
                    or not _consistent(row.get("result", ""), yes_value)):
                raise ValueError
        except (ValueError, KeyError, TypeError, OverflowError):
            if invalid is not None:
                invalid.append(index)
            continue
        _insert(out, row["ticker"], {"yes_value": yes_value, "result": row.get("result", ""),
                                     "settled_ts": row["settled_ts"]})
    return out


def save_outcomes(path, new: Dict[str, Dict[str, Any]]) -> None:
    """Append ``new`` outcomes to the cache file."""
    if not new:
        return
    p = Path(path)
    with writer_lock(p):
        current = load_outcomes(p)
        rows = []
        for ticker, o in sorted(new.items()):
            if (not isinstance(ticker, str) or not ticker.strip()
                    or not isinstance(o, dict) or not _valid_time(o.get("settled_ts"))
                    or type(o.get("yes_value")) not in (int, float)
                    or not _consistent(o.get("result", ""), o["yes_value"])):
                raise ValueError("Invalid outcome")
            if ticker not in current:
                rows.append({"ticker": ticker, "yes_value": o["yes_value"],
                             "result": o.get("result", ""), "settled_ts": o["settled_ts"]})
            _insert(current, ticker, o)
        if rows:
            append_locked(p, rows)


async def fetch_outcomes(client, tickers: Iterable[str], batch: int = 40) -> Dict[str, Dict[str, Any]]:
    """Ask Kalshi how ``tickers`` resolved. Markets that have not settled are left out."""
    wanted: List[str] = sorted(set(tickers))
    found: Dict[str, Dict[str, Any]] = {}
    for i in range(0, len(wanted), batch):
        chunk = wanted[i:i + batch]
        for path in (LIVE_PATH, HISTORICAL_PATH):
            missing = [t for t in chunk if t not in found]
            if not missing:
                break
            resp = await client._make_authenticated_request(
                "GET", path, params={"tickers": ",".join(missing), "limit": 100})
            for market in (resp or {}).get("markets") or []:
                outcome = parse_outcome(market)
                if outcome and market.get("ticker") in missing:
                    _insert(found, market["ticker"], outcome)
    return found
