"""Print one public Kalshi snapshot or verified binary settlement as JSONL.

This separate opt-in command uses anonymous GETs only. The paper runner itself
stays offline. Redirect stdout to a private file outside version control.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.client import HTTPException, HTTPSConnection
import json

from kalshi_toolbox.paper import records
from kalshi_toolbox.paper.study import validate_ticker

HOST = "external-api.kalshi.com"


class _PublicError(Exception):
    """Only messages we construct here may reach stderr."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _get(path: str) -> dict:
    connection = HTTPSConnection(HOST, timeout=10)
    try:
        connection.request(
            "GET", path, headers={"Accept": "application/json", "User-Agent": "KalshiBot-paper/1"}
        )
        response = connection.getresponse()
        if response.status == 429:
            raise _PublicError("Rate limited (429). Try again later.")
        if response.status != 200:
            raise _PublicError("The public API did not return a successful response.")
        data = response.read(records.MAX_LINE + 1)
    finally:
        connection.close()
    if len(data) > records.MAX_LINE:
        raise ValueError
    # Ignore unrelated float-valued fields in market metadata. Any numbers
    # selected for output are independently type-checked by the paper parser.
    obj = json.loads(
        data.decode("utf-8"), object_pairs_hook=records._object, parse_constant=records._reject
    )
    if not isinstance(obj, dict):
        raise ValueError
    return obj


def _payout(market: dict, closed: datetime, now: datetime) -> dict:
    result = market["result"]
    if market["status"] != "finalized" or result not in ("yes", "no"):
        raise _PublicError("No finalized binary outcome is available.")
    expected = "1.0000" if result == "yes" else "0.0000"
    if market["settlement_value_dollars"] != expected:
        raise _PublicError("The settlement value does not confirm the binary outcome.")
    row = {name: market[name] for name in ("ticker", "settlement_ts", "result")}
    if not closed <= records.outcome(row).at <= now:
        raise ValueError
    return row


def _read(ticker: str, settlement: bool) -> dict:
    try:
        validate_ticker(ticker)
    except ValueError:
        raise _PublicError("Expected one uppercase public market ticker.") from None
    path = f"/trade-api/v2/markets/{ticker}"
    market = _get(path)["market"]
    if (
        market["ticker"] != ticker
        or market["market_type"] != "binary"
        or market["notional_value_dollars"] != "1.0000"
        or market.get("is_provisional", False) is not False
    ):
        raise _PublicError("Expected the requested non-provisional $1 binary market.")
    now = _now()
    close = records._when(market["close_time"])
    if settlement:
        return _payout(market, close, now)

    if (
        market["status"] != "active"
        or market["result"] not in ("", None)
        or market.get("settlement_ts") is not None
        or not records._when(market["open_time"]) <= now < close
    ):
        raise _PublicError("Market is not open for paper observation.")
    event = market["event_ticker"]
    validate_ticker(event)
    response = _get(path + "/orderbook?depth=1")
    if response.get("ticker", ticker) != ticker:
        raise ValueError
    book = response["orderbook_fp"]
    captured = _now()
    if captured < now or captured >= close:
        raise _PublicError("Clock changed or the market reached its close during capture.")
    row = {
        "ticker": ticker,
        "event_ticker": event,
        "captured_at": captured.isoformat(),
        "close_time": market["close_time"],
        "orderbook_fp": {side: book[side] for side in ("yes_dollars", "no_dollars")},
    }
    records.snapshot(row)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("ticker", help="one public binary market ticker")
    parser.add_argument("--settlement", action="store_true", help="get the final outcome instead")
    args = parser.parse_args(argv)
    try:
        row = _read(args.ticker, args.settlement)
        output = json.dumps(row, allow_nan=False, separators=(",", ":"))
        if len(output) + 1 > records.MAX_LINE:
            raise ValueError
    except _PublicError as exc:
        parser.error(str(exc))
    except (HTTPException, OSError):
        parser.error("Public market data unavailable. No record was captured.")
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        parser.error("Inconsistent or unsupported public market data. No record was captured.")
    print(output)


if __name__ == "__main__":
    main()
