"""Settlement results for markets in the corpus, cached next to it.

A backtest needs to know how each market resolved. Kalshi serves recent markets
from ``/markets`` and older ones from ``/historical/markets``; this module asks
both, keeps what has settled, and appends it to ``outcomes.jsonl`` so each
ticker is only fetched once.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

OUTCOMES_FILE = "outcomes.jsonl"
LIVE_PATH = "/trade-api/v2/markets"
HISTORICAL_PATH = "/trade-api/v2/historical/markets"
SETTLED_STATUSES = ("finalized", "settled")


def parse_outcome(market: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """``{"yes_value", "result", "settled_ts"}`` for a settled market, else None.

    ``yes_value`` is what one YES contract paid, in dollars: 1.0, 0.0, or a
    value in between for a market that settled at a fraction.
    """
    if not isinstance(market, dict) or market.get("status") not in SETTLED_STATUSES:
        return None
    settled_ts = market.get("settlement_ts")
    if not settled_ts:
        return None
    result = market.get("result") or ""
    raw = market.get("settlement_value_dollars")
    try:
        yes_value = float(raw) if raw not in (None, "") else {"yes": 1.0, "no": 0.0}[result]
    except (KeyError, TypeError, ValueError):
        return None
    if not 0.0 <= yes_value <= 1.0:
        return None
    return {"yes_value": yes_value, "result": result, "settled_ts": settled_ts}


def load_outcomes(path) -> Dict[str, Dict[str, Any]]:
    """The cached outcomes, keyed by ticker. A missing file is an empty cache."""
    out: Dict[str, Dict[str, Any]] = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        try:                    # a damaged or hand-edited line is dropped, never trusted
            row = json.loads(line)
            yes_value = float(row["yes_value"])
            if not (isinstance(row["ticker"], str) and row["ticker"] and 0.0 <= yes_value <= 1.0):
                continue
            out[row["ticker"]] = {"yes_value": yes_value, "result": row.get("result", ""),
                                  "settled_ts": str(row["settled_ts"])}
        except (ValueError, KeyError, TypeError):
            continue
    return out


def save_outcomes(path, new: Dict[str, Dict[str, Any]]) -> None:
    """Append ``new`` outcomes to the cache file."""
    if not new:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        for ticker, o in sorted(new.items()):
            f.write(json.dumps({"ticker": ticker, **o}) + "\n")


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
                    found[market["ticker"]] = outcome
    return found
