"""Rebuild paired receipts from the fixed fictional starter, never from a user file.

The web fixture stores 80 rows per seed at size ten. The parity check compares
all smaller sizes and their fees against separate, uncompressed Python runs.
"""
import argparse
import asyncio
import hashlib
import json
import re
import runpy
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BASE = runpy.run_path(str(ROOT / "scripts/export-practice.py"))
cents = BASE["cents"]
MARKETS = [f"DEMO-{i:03d}" for i in range(1, 81)]


def indexed(trades):
    by_market = {t["ticker"]: t for t in trades}
    if len(trades) != len(MARKETS) or set(by_market) != set(MARKETS):
        raise ValueError("Each fictional market must settle exactly once")
    return by_market


def checked(t, days, count):
    n, p = t["count"], cents(t["price"])
    fee, net = cents(t["fee"]), cents(t["pnl"])
    if (type(n) is not int or not 1 <= n <= count or not 1 <= p <= 99
            or type(t["won"]) is not bool or t["how"] != "settled" or t["side"] != "yes"
            or t["opened"] not in days or fee < 0):
        raise ValueError("Expected a settled fictional YES purchase")
    paid = 100 if t["won"] else 0
    if (n * p != cents(t["cost"]) or n * paid != cents(t["proceeds"])
            or n * (paid - p) - fee != net):
        raise ValueError("Purchase, payout and fee must reconcile for each fill")
    return days[t["opened"]], p, n, paid, fee, net


def receipts(full, limited, days, count):
    first, second = indexed(full), indexed(limited)
    pairs = []
    for key in MARKETS:
        a, b = first[key], second[key]
        day, price, n, paid, fee, net = checked(a, days, count)
        other_day, other_price, size, other_paid, other_fee, other_net = checked(b, days, count)
        if (n != count or a["closed"] != b["closed"] or paid != other_paid
                or other_day < day or (day == other_day and price != other_price)):
            raise ValueError("Expected two fills from the same fictional market")
        pairs.append([day, price, other_day, other_price, size, paid, fee, other_fee, net, other_net])
    return pairs


def simulate(seed, count, script):
    from kalshi_toolbox.sim.practice import _compare, _decisions

    calendar, outcomes = _decisions(seed, str(script))
    days = {when.isoformat(): i for i, (when, _) in enumerate(calendar, 1)}
    (full, a), (limited, b) = asyncio.run(_compare(calendar, outcomes))
    BASE["check_result"](a, count, False)
    BASE["check_result"](b, count, True)
    return receipts(full.trades, limited.trades, days, count)


def render(all_sizes):
    sample = json.loads((ROOT / "lib/practice.json").read_bytes())
    revision = sample["revision"]
    if sample["source"] != "fictional" or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected the fictional practice sample")
    starter = files("kalshi_toolbox.sim").joinpath("starter.py").read_bytes()
    if (hashlib.sha256(starter).hexdigest() != BASE["STARTER_SHA"]
            or starter.decode() != sample["starter"]):
        raise ValueError("Check the installed preview before rebuilding the examples")
    runs = []
    with TemporaryDirectory() as folder:
        for count in range(1, 11) if all_sizes else [10]:
            script = Path(folder) / f"example_{count}.py"
            with script.open("xb") as f:
                f.write(starter.replace(b"COUNT = 10", f"COUNT = {count}".encode()))
            for seed in range(1, 7):
                pairs = simulate(seed, count, script)
                if not all_sizes:
                    pairs = [dict(day=d, price=p, shownDay=s, shownPrice=q, size=n, payout=w)
                             for d, p, s, q, n, w, *_ in pairs]
                runs.append(dict(seed=seed, count=count, pairs=pairs))
    return json.dumps(dict(source="fictional", revision=revision, runs=runs), separators=(",", ":"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--export", action="store_true", help="Print a new compact site fixture")
    options.add_argument("--all", action="store_true", help="Print every pair for the parity check")
    args = parser.parse_args()
    payload = render(args.all)
    if args.export or args.all:
        print(payload)
    elif (payload + "\n").encode() != (ROOT / "lib/practice-fills.json").read_bytes():
        raise SystemExit("The bundled fictional fills differ. Review the installed preview.")
    else:
        print("All 480 pairs match at ten contracts per order.")
