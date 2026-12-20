"""Print only aggregate paths from the toolkit's public, fictional demo."""

import asyncio
import json
import sys
from decimal import Decimal

from kalshi_toolbox.sim.commands import reckless_decide
from kalshi_toolbox.sim.exchange import parse_ts
from kalshi_toolbox.sim.replay import replay
from kalshi_toolbox.sim.synthetic import demo_days, demo_decide


def cents(amount):
    value = Decimal(str(amount)) * 100
    if value != value.to_integral_value():
        raise ValueError("The simulator no longer uses whole cents")
    return int(value)


def path(result, days):
    if result.open or len(days) != result.days or result.days != 30:
        raise ValueError("Expected the fully settled fictional month")
    if len(result.equity_curve) != result.days + 2 or any(
        position != result.days for position, _ in result.settlement_points
    ):
        raise ValueError("Unexpected timing in the synthetic month")
    # This demo buys each fictional market at most once and holds to payout.
    # Use the resulting fee receipts, never a fresh fee estimate.
    trades = {row["ticker"]: row for row in result.trades}
    if (
        len(trades) != len(result.trades)
        or len(trades) != len(result.entries)
        or any(row["how"] != "settled" for row in trades.values())
    ):
        raise ValueError("Expected one receipt per fill")

    values = [cents(value) for _, value in result.curve_with_settlements()]
    cash, fees, fills, counts = [], [], [], []
    available = cents(result.start_cash)
    charged = 0
    opened, held = set(), set()

    def record():
        value = values[len(cash)]
        if not 0 <= available <= value or (not held and value != available):
            raise ValueError("Cash and position values do not reconcile")
        cash.append(available)
        fees.append(charged)
        fills.append(len(opened))
        counts.append(len(held))

    def settle(rows):
        nonlocal available
        for row in rows:
            held.remove(row["ticker"])
            available += cents(row["proceeds"])

    record()
    for day in days:
        settle(day["settled"])
        for fill in day["bought"]:
            key = fill["ticker"]
            trade = trades[key]
            if (
                key in opened
                or trade["count"] != fill["count"]
                or trade["side"] != fill["side"]
            ):
                raise ValueError("Unexpected fill receipt")
            opened.add(key)
            held.add(key)
            fee = cents(trade["fee"])
            charged += fee
            available -= cents(trade["cost"]) + fee
        if (
            available != cents(day["cash"])
            or len(held) != day["open"]
            or values[len(cash)] != cents(day["equity"])
        ):
            raise ValueError("Daily account does not match the simulation")
        record()

    # The simulator groups simultaneous final payouts in one observation.
    # It also emits a final observation if nothing was left to settle.
    remaining = {}
    for key in held:
        trade = trades[key]
        remaining.setdefault(parse_ts(trade["closed"]), []).append(trade)
    if len(remaining) != len(result.settlement_points) + 1 and remaining:
        raise ValueError("Unexpected number of payout checks")
    for when in sorted(remaining):
        settle(remaining[when])
        record()
    if not remaining:
        record()
    if (
        held
        or opened != trades.keys()
        or len(values) != len(cash)
        or charged != cents(result.fees)
        or available != cents(result.end_cash)
        or available != cents(result.end_equity)
    ):
        raise ValueError("Incomplete final account")
    return dict(
        balance=values,
        days=result.days,
        fees=charged,
        fills=len(opened),
        finalChecks=len(result.settlement_points) + 1,
        cash=cash,
        feesPaid=fees,
        fillsToDate=fills,
        open=counts,
    )


async def simulate(snapshots, decide, outcomes):
    days = []
    result = await replay(snapshots, decide, outcomes, on_day=days.append)
    return path(result, days)


async def examples():
    runs = []
    # Start at the CLI default. Retain the whole contiguous set, including losses.
    for seed in (6, 1, 2, 3, 4, 5):
        snapshots, outcomes = demo_days(seed=seed)
        signal = await simulate(snapshots, demo_decide, outcomes)
        always = await simulate(snapshots, reckless_decide, outcomes)
        runs.append(dict(seed=seed, signal=signal, always=always))
    return runs


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("This exporter only supports the built-in synthetic demo.")
    print(json.dumps(asyncio.run(examples()), separators=(",", ":"), allow_nan=False))
