"""Read unsettled positions and report indicative bid values. No order methods.

Use --demo offline. An explicit --equity selects private authenticated reads.
A bid does not establish depth, a liquidation value or ownership.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
import json
import re

from kalshi_toolbox.utils.account_pages import fetch_all_pages, inventory_units
from kalshi_toolbox.utils.market_evidence import exit_bids, market_for_ticker


def family_of(ticker: str) -> str:
    """Group by prefix for inspection. One prefix can span several events."""
    return ticker.split("-", 1)[0] or "other"


def _amount(value) -> Decimal:
    """Nonnegative dollars, including up to six places for quantity × price."""
    if type(value) not in (str, int, float, Decimal):
        raise ValueError("Invalid dollar amount")
    text = format(Decimal(str(value)), "f") if type(value) is float else str(value)
    if not re.fullmatch(r"(?:[0-9]{1,13}(?:\.[0-9]{1,6})?|\.[0-9]{1,6})", text):
        raise ValueError("Invalid dollar amount")
    return Decimal(text)


def _equity(value) -> Decimal:
    amount = _amount(value)
    if not amount:
        raise ValueError("Expected positive equity")
    return amount


def _number(amount: Decimal) -> float:
    # Keep JSON compatible without silently changing a large high-precision total.
    result = float(amount)
    if Decimal(str(result)) != amount:
        raise ValueError("Dollar total exceeds supported precision")
    return result


def _mark(reply: dict, ticker: str, side: str) -> tuple[Decimal | None, str]:
    market = market_for_ticker(reply, ticker)
    if (market["status"] != "active" or market.get("result") not in (None, "")
            or market.get("settlement_ts") is not None or market.get("is_provisional", False) is not False
            or market.get("market_type") != "binary" or _amount(market.get("notional_value_dollars")) != 1):
        raise ValueError("Unsupported market")
    close = datetime.fromisoformat(market["close_time"])
    if close.tzinfo is None or close <= datetime.now(timezone.utc):
        raise ValueError("Market closed")
    name = side + "_bid"
    if name not in market and name + "_dollars" not in market:
        raise ValueError("Missing bid")
    yes, no = exit_bids(market)
    price = yes if side == "yes" else no
    return (Decimal(str(price)) if price else None), close.date().isoformat()


async def read_positions(client) -> list[dict]:
    """Check the entire inventory before fetching a bid. Keep unpriced exposure."""
    rows = await fetch_all_pages(client.get_positions, "market_positions")
    units = inventory_units(rows)
    costs = {
        row["ticker"]: _amount(row.get("market_exposure_dollars"))
        for row in rows if units[row["ticker"]]
    }
    result = []
    for ticker, cost in costs.items():
        side = "yes" if units[ticker] > 0 else "no"
        count = Decimal(abs(units[ticker])) / 100
        try:
            price, close = _mark(await client.get_market(ticker), ticker, side)
            reason = "bid" if price is not None else "zero_bid"
        except Exception:
            # A transport error cannot turn a holding into a zero-dollar mark.
            price, close, reason = None, "", "unavailable"
        value = count * price if price is not None else None
        result.append({
            "ticker": ticker, "family": family_of(ticker), "side": side,
            "count": _number(count), "cost": _number(cost), "max_loss": _number(cost),
            "value": _number(value) if value is not None else None,
            "mtm": _number(value - cost) if value is not None else None,
            "mark": reason, "mark_is_zero_bid": reason == "zero_bid", "close": close,
        })
    return result


async def collect() -> list[dict]:
    """Opt-in account route. The offline example never imports the API client."""
    from kalshi_toolbox.clients.kalshi_client import KalshiClient

    client = KalshiClient()
    try:
        return await read_positions(client)
    finally:
        await client.close()


def _totals(rows: list[dict]) -> dict:
    exposure = marked = unmarked = Decimal(0)
    zero = missing = 0
    for row in rows:
        cost = _amount(row["cost"])
        exposure += cost
        if row["mark_is_zero_bid"] or row.get("value") is None:
            unmarked += cost
            if row["mark_is_zero_bid"]:
                zero += 1
            else:
                missing += 1
        else:
            marked += _amount(row["value"])
    return {
        "n": len(rows), "marked": len(rows) - missing - zero,
        "zero_bid": zero, "unavailable": missing, "cost": _number(exposure),
        "unmarked_exposure": _number(unmarked), "marked_subtotal": _number(marked),
        "value": None if missing or zero else _number(marked),
    }


def summarize(positions: list[dict], equity) -> dict:
    """Group without dropping unpriced rows or summing per-position rounded cents."""
    capital = _equity(equity)
    families = defaultdict(list)
    for position in positions:
        families[position["family"]].append(position)
    groups = []
    for name, rows in families.items():
        metrics = _totals(rows)
        percentage = _amount(metrics["cost"]) / capital * 100
        groups.append({
            "family": name, **metrics, "exposure_pct_equity": float(round(percentage, 6)),
            # Legacy keys are exposure proxies. They do not model offsets or fees.
            "max_loss": metrics["cost"], "max_loss_pct_equity": float(round(percentage, 1)),
        })
    totals = _totals(positions)
    return {
        "positions": totals["n"], "total_cost": totals["cost"],
        "complete": totals["value"] is not None, "total_value_bid_marked": totals["value"],
        "marked": totals["marked"], "marked_subtotal": totals["marked_subtotal"],
        "unmarked_exposure": totals["unmarked_exposure"],
        "zero_bid": totals["zero_bid"], "unavailable": totals["unavailable"],
        "by_family": sorted(groups, key=lambda r: (-r["cost"], r["family"])),
        "basis": "market_exposure_dollars", "valuation": "indicative_bid_without_depth_or_fees",
        "legacy_max_loss_basis": "reported_exposure_only",
    }


class _Example:
    """Public fictional fixture. Implements two read methods only."""

    async def get_positions(self, *, limit, cursor):
        terms = [("SAMPLE-A", "0.50", "0.22"), ("SAMPLE-B", "-0.25", "0.13"),
                 ("QUIET-A", "2", "0.82"), ("UNKNOWN-A", "-1", "0.54")]
        rows = [
            {"ticker": ticker, "position_fp": count, "market_exposure_dollars": cost}
            for ticker, count, cost in terms
        ]
        return {"market_positions": rows, "cursor": ""}

    async def get_market(self, ticker):
        if ticker == "UNKNOWN-A":
            raise TimeoutError
        bids = {"SAMPLE-A": ("0.4001", "0.56"), "SAMPLE-B": ("0.35", "0.61"), "QUIET-A": ("0", "0.56")}
        yes, no = bids[ticker]
        return {"market": {
            "ticker": ticker, "status": "active", "market_type": "binary",
            "notional_value_dollars": "1.0000", "close_time": "2099-01-01T00:00:00Z",
            "yes_bid_dollars": yes, "no_bid_dollars": no,
        }}


def _display(report: dict):
    def money(value):
        return "withheld" if value is None else "$" + f"{value:.6f}".rstrip("0").rstrip(".")

    print("Fictional holdings" if report["source"] == "fictional" else "Private account · read only")
    print(f"{'Group':<16} {'Held':>4} {'Exposure':>12} {'% equity':>10} {'Bid value':>13} {'No bid':>7} {'Unknown':>8}")
    for r in report["by_family"]:
        print(f"{r['family']:<16} {r['n']:4d} {money(r['cost']):>12} {r['exposure_pct_equity']:9.2f}% "
              f"{money(r['value']):>13} {r['zero_bid']:7d} {r['unavailable']:8d}")
    print(f"Bid value {money(report['total_value_bid_marked'])} · "
          f"{report['marked']} of {report['positions']} holdings priced")
    if not report["complete"]:
        print(f"Priced subtotal {money(report['marked_subtotal'])} · "
              f"unpriced exposure {money(report['unmarked_exposure'])}")
    print(f"Reported exposure {money(report['total_cost'])} · series grouped by prefix")
    print("Indicative bids exclude depth, fees and resting orders. Ownership is unverified.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="use fictional holdings offline")
    mode.add_argument("--equity", help="read the account using this positive dollar equity for percentages")
    parser.add_argument("--show-families", action="store_true", help="include private series names locally")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        equity = _equity("10" if args.demo else args.equity)
    except ValueError:
        parser.error("Equity must be a positive dollar amount with at most six decimal places.")
    try:
        rows = asyncio.run(read_positions(_Example()) if args.demo else collect())
        report = summarize(rows, equity)
    except Exception:
        parser.error("Cannot verify account exposure. Check the client, configuration and position records.")
    report["source"] = "fictional" if args.demo else "account"
    if not args.demo and not args.show_families:
        for i, group in enumerate(report["by_family"], 1):
            group["family"] = f"Group {i}"
    if args.json:
        print(json.dumps(report, allow_nan=False, indent=2))
    else:
        _display(report)


if __name__ == "__main__":
    main()
