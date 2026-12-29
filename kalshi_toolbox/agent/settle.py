"""Settlement tracking — measures REALIZED edge from Kalshi's authoritative
/portfolio/settlements records. Appends settled outcomes to a git-ignored local
log and summarizes win-rate / P&L. This closes the learning loop: it's how we
find out whether the near-certain-NO edge is real on Kalshi.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from kalshi_toolbox.agent import journal_store
from kalshi_toolbox.agent.runtime import record_path
from kalshi_toolbox.utils.account_pages import fetch_all_pages

DEFAULT_SETTLEMENTS_PATH = "data/runtime/settlements.jsonl"

# Settlement history only grows, so the cap is far above any account: 1,000,000 rows.
SETTLEMENT_MAX_PAGES = 5000


def _f(rec: Dict[str, Any], k: str) -> float:
    try:
        return float(rec.get(k) or 0)
    except (TypeError, ValueError):
        return 0.0


def side_won(side: Optional[str], result: Optional[str]) -> Optional[bool]:
    """None when the market had no winning side (void, scalar or unreadable result)."""
    return side == result if result in ("yes", "no") else None


def settlement_pnl(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Realized outcome for one settlement record, or None if no position held.

    revenue is in cents (value=100 == $1.00 settlement); cost/fee in dollars.
    pnl = revenue - cost - fees. won = held side matched market_result, or None
    when the result is neither yes nor no.
    """
    yc, nc = _f(rec, "yes_count_fp"), _f(rec, "no_count_fp")
    if yc <= 0 and nc <= 0:
        return None
    held_side = "yes" if yc >= nc else "no"
    x = yc if held_side == "yes" else nc
    count = int(x) if x == int(x) else x
    result = rec.get("market_result")
    cost = _f(rec, "yes_total_cost_dollars") + _f(rec, "no_total_cost_dollars")
    fee = _f(rec, "fee_cost")
    revenue = _f(rec, "revenue") / 100.0
    return {
        "ticker": rec.get("ticker"),
        "event": rec.get("event_ticker"),
        "held_side": held_side,
        "count": count,
        "won": side_won(held_side, result),
        "result": result,
        "cost": round(cost, 4),
        "revenue": round(revenue, 4),
        "fee": fee,
        "pnl": round(revenue - cost - fee, 4),
        "settled_time": rec.get("settled_time"),
    }


def series_category(ticker: Optional[str]) -> str:
    """The Kalshi *series* code — the natural category for a market.

    Kalshi tickers are ``SERIES-<event>-<market>`` (e.g. ``KXCPI-26JUN-3.2``,
    ``KXNBA-26-SAS``). The series prefix (``KXCPI``, ``KXNBA``) is exactly the
    granularity real edge lessons live at — economic-data buckets, sports
    brackets — so we use it verbatim as the category. Deterministic, no
    hand-maintained taxonomy. Empty string when the ticker is missing.
    """
    if not ticker:
        return ""
    return str(ticker).split("-", 1)[0]


def settlement_to_record(settlement: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Turn one *normalized* settlement (``settlement_pnl`` shape) into a
    journal-shaped SETTLED record so the learnings/policy pipeline can learn from
    authoritative outcomes, not just my own journaled trades.

    ``side`` = the held side; ``category`` = the Kalshi series; ``outcome`` =
    ``{won, pnl}`` from the settlement. ``est_prob`` is None — a settlement
    carries no *prediction*, so these records inform blocks/side-warnings (from
    realized pnl) but never calibration/haircuts (which need a real est_prob).
    Provenance is tagged ``source="settlement"`` — deliberately NOT ``method``,
    which means *research method* ("manual"/"workflow") and is a blockable
    dimension; a data source must not masquerade as a losing strategy. ``price``
    is the average entry price (cost/count). Returns None when no side was held.
    PURE.
    """
    side = settlement.get("held_side")
    result = settlement.get("result")
    if not side or result is None:
        return None
    x = float(settlement.get("count") or 0)
    count = int(x) if x == int(x) else x
    cost = float(settlement.get("cost") or 0.0)
    price = round(cost / count, 6) if count else 0.0
    return {
        "ticker": settlement.get("ticker"),
        "side": side,
        "action": "buy",
        "count": count,
        "price": price,
        "est_prob": None,
        "edge": None,
        "rationale": "",
        "category": series_category(settlement.get("ticker")),
        "order_id": None,
        "source": "settlement",
        "outcome": {
            # Recompute from the held side and result rather than trusting the
            # upstream ``won`` — this drives the policy's block signal, so keep it
            # decoupled from any future change to settlement_pnl's semantics.
            "won": side_won(side, result),
            "pnl": round(float(settlement.get("pnl") or 0.0), 4),
            "settled_time": settlement.get("settled_time"),
        },
    }


async def fetch_settlements(kalshi_client) -> List[Dict[str, Any]]:
    """Every settlement on the account. Raises when the full list cannot be read."""
    async def page(cursor=None, **params):
        if cursor:
            params["cursor"] = cursor
        return await kalshi_client._make_authenticated_request(
            "GET", "/trade-api/v2/portfolio/settlements", params=params)

    return await fetch_all_pages(page, "settlements", max_pages=SETTLEMENT_MAX_PAGES)


def load_settlements(path: str = DEFAULT_SETTLEMENTS_PATH) -> List[Dict[str, Any]]:
    """Keep readable lines for diagnosis and mark damaged snapshots incomplete."""
    return journal_store.read(record_path(DEFAULT_SETTLEMENTS_PATH, path))


def unseen_settlements(existing: list[dict], rows: list[dict]) -> list[dict]:
    """Use the same first observation for previews and persisted batches."""
    seen = {(r.get("ticker"), r.get("settled_time")) for r in existing}
    new = []
    for row in rows:
        key = row.get("ticker"), row.get("settled_time")
        if key not in seen:
            new.append(row)
            seen.add(key)
    return new


def record_settlements(rows: List[Dict[str, Any]], path: str = DEFAULT_SETTLEMENTS_PATH) -> List[Dict[str, Any]]:
    """Append new settled rows, deduped by (ticker, settled_time). Returns the new ones."""
    p = record_path(DEFAULT_SETTLEMENTS_PATH, path)
    existing = journal_store.read(p)
    if not existing.complete:
        raise ValueError("Incomplete settlement file. Preserve it and review the damaged rows.")
    new = unseen_settlements(existing, rows)
    if new:
        existing.extend(new)
        journal_store.save(existing, p)
    return new


def summarize_settlements(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Win rates cover markets with a winning side; P&L covers every row."""
    n = len(rows)
    # Rows saved by earlier releases hold won=False for void and scalar markets.
    won = [side_won(r.get("held_side"), r["result"]) if "result" in r else r.get("won") for r in rows]
    wins = sum(1 for w in won if w)
    decided = n - won.count(None)
    pnl = sum(r.get("pnl", 0.0) for r in rows)
    by_side: Dict[str, Dict[str, Any]] = {}
    for r, w in zip(rows, won):
        d = by_side.setdefault(r.get("held_side", "?"), {"n": 0, "wins": 0, "pnl": 0.0})
        d["n"] += 1
        d["wins"] += 1 if w else 0
        if w is None:
            d["undecided"] = d.get("undecided", 0) + 1
        d["pnl"] = round(d["pnl"] + r.get("pnl", 0.0), 4)
    return {
        "n": n,
        "wins": wins,
        "win_rate": (wins / decided if decided else None),
        "pnl": round(pnl, 4),
        "by_side": by_side,
    }
