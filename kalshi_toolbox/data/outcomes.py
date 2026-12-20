"""Settlement results for markets in the corpus, cached next to it.

A backtest needs to know how each market resolved. Kalshi serves recent markets
from ``/markets`` and older ones from ``/historical/markets``; this module asks
both, keeps what has settled, and appends it to ``outcomes.jsonl`` so each
ticker is only fetched once.
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from kalshi_toolbox.utils.balances import fixed_amount
from kalshi_toolbox.utils.order_evidence import identifier
from kalshi_toolbox.utils.pagination import MAX_PAGES, fetch_all_pages
from kalshi_toolbox.utils.records import append_locked, writer_lock
from kalshi_toolbox.utils.settlement import dollar_contract_matches, final_yes_value
from kalshi_toolbox.utils.strict_json import loads

OUTCOMES_FILE = "outcomes.jsonl"
LIVE_PATH = "/trade-api/v2/markets"
HISTORICAL_PATH = "/trade-api/v2/historical/markets"
SETTLED_STATUSES = ("finalized", "settled")
PENDING_STATUSES = ("initialized", "active", "inactive", "closed", "determined", "disputed", "amended")


def _utc(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Missing settlement time")
    try:
        stamp = datetime.fromisoformat(value)
        if stamp.utcoffset() is not None:
            return stamp.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        pass
    raise ValueError("Invalid settlement time")


def _payout(row: dict, raw: object) -> Decimal:
    result = row.get("result", "")
    if result not in ("yes", "no", "scalar", ""):
        raise ValueError("Unknown settlement result")
    # A legacy fractional receipt can have a blank label and an explicit price.
    # No per-contract YES payout represents a void refund.
    value = final_yes_value("finalized", result or "scalar", raw)
    if value is None or not dollar_contract_matches(row, value):
        raise ValueError("Invalid settlement payout")
    if (
        "yes_settlement_value_dollars" in row
        and fixed_amount(row["yes_settlement_value_dollars"]) != value
    ):
        raise ValueError("Conflicting YES payout")
    return value


def checked_outcome(ticker: str, row: dict) -> dict:
    """Validate a replay outcome before dropping redundant evidence."""
    identifier(ticker)
    if (
        not isinstance(row, dict)
        or row.get("ticker", ticker) != ticker
        or row.get("market_ticker", ticker) != ticker
        or row.get("status", "finalized") not in SETTLED_STATUSES
        or type(row.get("yes_value")) not in (float, int)
    ):
        raise ValueError("Invalid outcome")
    when = _utc(row.get("settled_ts"))
    if "settlement_ts" in row and _utc(row["settlement_ts"]) != when:
        raise ValueError("Conflicting settlement times")
    # Convert tiny floats like 1e-6 into ordinary fixed-point text.
    value = _payout(row, str(Decimal(str(row["yes_value"]))))
    if "settlement_value_dollars" in row and fixed_amount(row["settlement_value_dollars"]) != value:
        raise ValueError("Conflicting settlement amounts")
    return {
        "yes_value": float(value),
        "result": row.get("result", ""),
        "settled_ts": row["settled_ts"],
    }


def _insert(target: dict, ticker: str, outcome: dict) -> None:
    prior = target.get(ticker)
    if prior is not None:
        if prior["yes_value"] != outcome["yes_value"] or _utc(prior["settled_ts"]) != _utc(
            outcome["settled_ts"]
        ):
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
    if market.get("market_ticker", market.get("ticker")) != market.get("ticker"):
        return None
    try:
        if "ticker" in market:
            identifier(market["ticker"])
        when = _utc(market.get("settlement_ts"))
        if "settled_ts" in market and _utc(market["settled_ts"]) != when:
            return None
        value = _payout(market, market.get("settlement_value_dollars"))
        if "yes_value" in market:
            if type(market["yes_value"]) not in (int, float) or market["yes_value"] != float(value):
                return None
    except ValueError:
        return None
    return {
        "yes_value": float(value),
        "result": market.get("result", ""),
        "settled_ts": market["settlement_ts"],
    }


def load_outcomes(path, *, invalid: list[int] | None = None) -> Dict[str, Dict[str, Any]]:
    """The cached outcomes, keyed by ticker. A missing file is an empty cache."""
    out: Dict[str, Dict[str, Any]] = {}
    p = Path(path)
    if not p.exists():
        return out
    for index, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:  # a damaged or hand-edited line is dropped, never trusted
            row = loads(line, exact_numbers=True)
            if isinstance(row, dict) and isinstance(row.get("yes_value"), str):
                row["yes_value"] = float(fixed_amount(row["yes_value"]))
            outcome = checked_outcome(row["ticker"], row)
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
            if invalid is not None:
                invalid.append(index)
            continue
        _insert(out, row["ticker"], outcome)
    return out


def save_outcomes(path, new: Dict[str, Dict[str, Any]]) -> None:
    """Append ``new`` outcomes to the cache file."""
    if not new:
        return
    p = Path(path)
    with writer_lock(p):
        damaged = []
        current = load_outcomes(p, invalid=damaged)
        if damaged:
            raise ValueError("Invalid outcome cache. Reconcile a copy before appending.")
        rows = []
        checked = {ticker: checked_outcome(ticker, o) for ticker, o in new.items()}
        for ticker, outcome in sorted(checked.items()):
            if ticker not in current:
                rows.append({"ticker": ticker, **outcome})
            _insert(current, ticker, outcome)
        if rows:
            append_locked(p, rows)


async def _market_rows(client, path: str, tickers: list[str]) -> list[dict]:
    async def get_page(*, limit, cursor):
        params = {"tickers": ",".join(tickers), "limit": limit}
        if cursor:
            params["cursor"] = cursor
        return await client._make_authenticated_request("GET", path, params=params)

    # A ticker-only /markets lookup must return all matches in one response.
    # The archive supports cursor pagination. Exhaust it before using any row.
    # https://docs.kalshi.com/getting_started/pagination
    return await fetch_all_pages(
        get_page, "markets", page_size=100, max_pages=1 if path == LIVE_PATH else MAX_PAGES
    )


async def fetch_outcomes(
    client, tickers: Iterable[str], batch: int = 40
) -> Dict[str, Dict[str, Any]]:
    """Look up payouts. Only markets absent from the current feed can be archived."""
    if type(batch) is not int or batch < 1 or isinstance(tickers, (str, bytes)):
        raise ValueError("Invalid outcome request")
    wanted = sorted({identifier(ticker) for ticker in tickers})
    if any("," in ticker for ticker in wanted):
        raise ValueError("Ambiguous ticker list")
    found: Dict[str, Dict[str, Any]] = {}
    for i in range(0, len(wanted), batch):
        missing = set(wanted[i : i + batch])
        for path in (LIVE_PATH, HISTORICAL_PATH):
            if not missing:
                break
            for market in await _market_rows(client, path, sorted(missing)):
                if not isinstance(market, dict):
                    raise ValueError("Invalid market row")
                ticker = identifier(market.get("ticker"))
                if ticker not in missing or market.get("market_ticker", ticker) != ticker:
                    raise ValueError("Duplicate or unexpected market")
                missing.remove(ticker)
                status = market.get("status")
                if status in PENDING_STATUSES:
                    continue
                if (
                    status in SETTLED_STATUSES
                    and market.get("result") == "void"
                    and all(market.get(k) in (None, "") for k in (
                        "settlement_value_dollars", "yes_settlement_value_dollars", "yes_value"
                    ))
                    and dollar_contract_matches(market, None)
                ):
                    # Refunds are not per-contract payouts. Keep the position unresolved.
                    continue
                outcome = parse_outcome(market)
                if outcome is None:
                    raise ValueError("Invalid market settlement")
                found[ticker] = outcome
    return found
