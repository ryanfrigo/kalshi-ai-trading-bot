"""Print public Kalshi snapshots or verified binary settlements as JSONL.

This separate opt-in command uses anonymous GETs only. The paper runner itself
stays offline. Redirect stdout to a private file outside version control.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.client import HTTPException, HTTPSConnection
import json

from kalshi_toolbox.paper import records
from kalshi_toolbox.paper.study import Snapshot, validate_ticker
from kalshi_toolbox.utils.account_pages import clean_response

HOST = "external-api.kalshi.com"
MAX_MARKETS = 20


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
    if not clean_response(obj):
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


def _markets(tickers: list[str]) -> list[dict]:
    """Market metadata is unordered. Match the entire set before using any row."""
    if len(tickers) == 1:
        rows = [_get(f"/trade-api/v2/markets/{tickers[0]}")["market"]]
    else:
        reply = _get("/trade-api/v2/markets?tickers=" + ",".join(tickers))
        rows = reply["markets"]
        if reply.get("cursor") != "" or not isinstance(rows, list):
            raise ValueError
    by_ticker = {}
    for row in rows:
        if (
            not clean_response(row)
            or row["ticker"] in by_ticker
            or row["market_type"] != "binary"
            or row["notional_value_dollars"] != "1.0000"
            or row.get("is_provisional", False) is not False
        ):
            raise _PublicError("Expected distinct non-provisional $1 binary markets.")
        by_ticker[row["ticker"]] = row
    if by_ticker.keys() != set(tickers):
        raise _PublicError("Market metadata did not match the requested tickers.")
    return [by_ticker[t] for t in tickers]


def _books(tickers: list[str]) -> list[dict]:
    if len(tickers) == 1:
        ticker = tickers[0]
        response = _get(f"/trade-api/v2/markets/{ticker}/orderbook?depth=1")
        if response.get("ticker", ticker) != ticker:
            raise ValueError
        return [response["orderbook_fp"]]

    # The book endpoint takes separate query parameters. Unlike metadata,
    # its reply promises exactly one book per ticker, in request order.
    query = "&".join(f"tickers={t}" for t in tickers)
    reply = _get("/trade-api/v2/markets/orderbooks?" + query)
    rows = reply["orderbooks"]
    if reply.get("cursor", "") != "" or not isinstance(rows, list):
        raise ValueError
    result = []
    for row, ticker in zip(rows, tickers, strict=True):
        if not clean_response(row) or row["ticker"] != ticker:
            raise ValueError
        result.append(row["orderbook_fp"])
    return result


def _capture(tickers: list[str], settlement: bool) -> list[dict]:
    if not 1 <= len(tickers) <= MAX_MARKETS or len(set(tickers)) != len(tickers):
        raise _PublicError(f"Choose 1 to {MAX_MARKETS} distinct public markets.")
    try:
        for ticker in tickers:
            validate_ticker(ticker)
    except ValueError:
        raise _PublicError("Expected uppercase public market tickers.") from None
    markets = _markets(tickers)
    now = _now()
    if settlement:
        return [_payout(m, records._when(m["close_time"]), now) for m in markets]

    for m in markets:
        validate_ticker(m["event_ticker"])
        if (
            m["status"] != "active"
            or m["result"] not in ("", None)
            or m.get("settlement_ts") is not None
            or not records._when(m["open_time"]) <= now < records._when(m["close_time"])
        ):
            raise _PublicError("A market is not open for paper observation.")

    books = _books(tickers)
    captured = _now()
    output = []
    for m, book in zip(markets, books, strict=True):
        if captured < now or captured >= records._when(m["close_time"]):
            raise _PublicError("Clock changed or a market reached its close during capture.")
        if not clean_response(book):
            raise ValueError
        ladders = {side: book[side] for side in ("yes_dollars", "no_dollars")}
        row = {
            "ticker": m["ticker"],
            "event_ticker": m["event_ticker"],
            "captured_at": captured.isoformat(),
            "close_time": m["close_time"],
            "orderbook_fp": ladders,
        }
        # Inspect every level in the batch before keeping just the best bids.
        records.snapshot(row)
        row["orderbook_fp"] = {side: levels[-1:] for side, levels in ladders.items()}
        output.append(row)
    return output


def _checked_rows(tickers: list[str], settlement: bool) -> list[dict]:
    """Keep network diagnostics and untrusted response fields out of caller errors."""
    try:
        return _capture(tickers, settlement)
    except _PublicError as exc:
        raise ValueError(str(exc)) from None
    except (HTTPException, OSError):
        raise ValueError("Public market data unavailable. No record was captured.") from None
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        raise ValueError("Inconsistent or unsupported public market data. No record was captured.") from None


def read_snapshot(ticker: str) -> Snapshot:
    """Read one active binary market and its top bids using anonymous GETs only."""
    return records.snapshot(_checked_rows([ticker], False)[0])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("tickers", metavar="TICKER", nargs="+", help=f"1 to {MAX_MARKETS} binary markets")
    parser.add_argument("--settlement", action="store_true", help="get the final outcome instead")
    args = parser.parse_args(argv)
    try:
        rows = _checked_rows(args.tickers, args.settlement)
        lines = [json.dumps(row, allow_nan=False, separators=(",", ":")) for row in rows]
        if any(len(line) + 1 > records.MAX_LINE for line in lines):
            raise ValueError("Public record exceeds the size limit.")
    except ValueError as exc:
        parser.error(str(exc))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
