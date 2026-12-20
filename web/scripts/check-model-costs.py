"""Compare a fictional replay export with the offline Python cost calculator.

Run with the installed preview from the site. Only the six fixed replays are
accepted. Supply the original simulation CSV and, optionally, its JSON plan.
"""

import csv
import io
import json
from decimal import Decimal
from pathlib import Path
import sys

from kalshi_toolbox.agent.scan_plan import estimate
from kalshi_toolbox.utils.strict_json import loads

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = (
    "source,bot,seed,selected,days,scans_per_day,markets_per_scan,extra_percent,"
    "calls_per_day,extra_calls_per_day,price_microusd,daily_microusd,budget_microusd,"
    "over_budget,replay_net_cents,model_cost_cents,adjusted_net_cents,revision"
).split(",")


def read(path, limit):
    if not path.is_file():
        raise ValueError
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError
    return data.decode("utf-8")


def expected():
    runs = json.loads((ROOT / "lib/replays.json").read_bytes())
    revision = json.loads((ROOT / "lib/checkup-samples.json").read_bytes())["revision"]
    for bot in ("signal", "always"):
        for run in sorted(runs, key=lambda r: r["seed"]):
            # Charge only the original 30 days. Settlements add no scan days.
            replay = run[bot]
            if (
                replay["days"] != 30
                or replay["open"][-1]
                or replay["cash"][-1] != replay["balance"][-1]
            ):
                raise ValueError
            net = replay["cash"][-1] - replay["cash"][0]
            for scans in range(25):
                plan = dict(
                    days=30,
                    markets_per_scan=20,
                    scans_per_day=scans,
                    extra_percent=19,
                    call_price_usd="0.007000",
                    daily_budget_usd="2.000000",
                    simulated_net_usd=f"{Decimal(net) / 100:.2f}",
                )
                report = estimate(plan)
                values = [
                    "simulation",
                    bot,
                    run["seed"],
                    "false",
                    30,
                    scans,
                    20,
                    19,
                    report["calls_per_day"],
                    report["extra_calls_per_day"],
                    7000,
                    Decimal(report["daily_cost_usd"]) * 1_000_000,
                    2_000_000,
                    str(report["status"] == "over_budget").lower(),
                    net,
                    Decimal(report["run_cost_usd"]) * 100,
                    Decimal(report["adjusted_net_usd"]) * 100,
                    revision,
                ]
                if any(isinstance(v, Decimal) and v != int(v) for v in values):
                    raise ValueError
                yield [str(int(v)) if isinstance(v, Decimal) else str(v) for v in values], plan


def check(sheet, chosen=None):
    rows = csv.reader(io.StringIO(read(sheet, 120_000), newline=""), strict=True)
    if next(rows, None) != COLUMNS:
        raise ValueError
    selected = None
    count = 0
    for actual, (row, plan) in zip(rows, expected(), strict=True):
        if len(actual) == len(COLUMNS) and actual[3] == "true" and selected is None:
            selected = plan
            row[3] = "true"
        if actual != row:
            raise ValueError
        count += 1
    if count != 300 or selected is None:
        raise ValueError
    if chosen is not None:
        packet = loads(read(chosen, 4096))
        if packet != selected or estimate(packet) != estimate(selected):
            raise ValueError


def main(paths):
    if len(paths) not in (1, 2) or paths[0] == "--help":
        print("Usage  python scripts/check-model-costs.py COSTS.csv [PLAN.json]")
        return 0 if paths == ["--help"] else 2
    try:
        check(*map(Path, paths))
    except (ValueError, OSError, RecursionError, csv.Error):
        print("Check failed. Use the original fictional export and the matching plan.")
        return 1
    print(
        "All 300 simulated costs match Python."
        + (" The selected plan also matches." if len(paths) == 2 else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
