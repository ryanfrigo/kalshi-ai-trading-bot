"""Recreate only fixed, fictional practice results from the installed preview.

Run with python -I -B and an isolated install. No user code, credentials, private
strategy files or exchange connections are needed. The only Python input to
--strategy is the reviewed starter with a constant integer substituted.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from decimal import Decimal
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
STARTER_SHA = "31ff9bed0e9abb88f862f5506efa8eec74186f9c3bad15b777e7e7f2d4f3eae3"


def cents(value):
    if type(value) not in (float, int):
        raise ValueError("Expected a number")
    amount = Decimal(str(value)) * 100
    if not amount.is_finite() or amount != amount.to_integral_value():
        raise ValueError("The simulator no longer uses whole cents")
    return int(amount)


def check_result(row, count, limited):
    for name in ("days", "open", "fills", "settled", "settled_contracts", "depth_missing",
                 "depth_checked", "depth_limited", "halted_days", "binary_settled"):
        if type(row[name]) is not int or row[name] < 0:
            raise ValueError("Missing example data")
    if (row["days"] != 30 or row["open"] or cents(row["open_cost"]) or row["depth_missing"]
            or row["halted_days"] or row["settled"] != row["fills"]
            or row["binary_settled"] != row["fills"] or not row["fills"]
            or cents(row["fees"]) != cents(row["settled_fees"])
            or type(row["brier_gain"]) not in (float, int) or row["brier_gain"] != 0):
        raise ValueError("Expected a settled month with the ask as the forecast")
    if row["depth_limited"] > row["depth_checked"] or bool(row["depth_checked"]) != limited:
        raise ValueError("Unexpected depth checks")
    quantity = row["settled_contracts"]
    if not limited and quantity != row["fills"] * count:
        raise ValueError("An ample-size practice order did not fill in full")
    if not row["fills"] <= quantity <= row["fills"] * count:
        raise ValueError("Unexpected order size")
    fees = cents(row["fees"])
    net = cents(row["closed_pnl"])
    if fees < 0 or abs(net + fees) > 100 * quantity:
        raise ValueError("Unexpected totals")
    return dict(contracts=quantity, orders=row["fills"], fees=fees, net=net)


def example(raw, seed, count):
    if raw["source"] != "synthetic" or raw["seed"] != seed or type(raw["seed"]) is not int:
        raise ValueError("Unexpected source")
    full = check_result(raw["unlimited"], count, False)
    shown = check_result(raw["displayed"], count, True)
    if cents(raw["pnl_change"]) != shown["net"] - full["net"]:
        raise ValueError("Change does not reconcile")
    return dict(seed=seed, count=count, full=full, shown=shown,
                limited=raw["displayed"]["depth_limited"])


def render():
    revision = json.loads((ROOT / "lib/checkup-samples.json").read_bytes())["revision"]
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected the site revision")
    starter = files("kalshi_toolbox.sim").joinpath("starter.py").read_bytes()
    if hashlib.sha256(starter).hexdigest() != STARTER_SHA:
        raise ValueError("Review the starter before using a new preview")
    runs = []
    with TemporaryDirectory() as folder:
        env = dict(PATH=os.defpath, HOME=folder, TMPDIR=folder, RUN_LIVE_TESTS="0")
        for count in range(1, 11):
            name = f"kalshibot_practice_{count}.py"
            script = Path(folder) / name
            with script.open("xb") as f:
                f.write(starter.replace(b"COUNT = 10", f"COUNT = {count}".encode()))
            for seed in range(1, 7):
                args = [sys.executable, "-I", "-B", "-m", "kalshi_toolbox.cli", "practice",
                        "--strategy", name, "--seed", str(seed), "--json"]
                response = subprocess.run(args, cwd=folder, env=env, timeout=30,
                                          stdin=subprocess.DEVNULL, capture_output=True)
                if response.returncode or response.stderr:
                    raise ValueError(f"Practice failed on seed {seed}, count {count}")
                runs.append(example(json.loads(response.stdout), seed, count))
    return json.dumps(dict(source="fictional", revision=revision, starter=starter.decode(), runs=runs),
                      separators=(",", ":")) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Write JSON to stdout after every check passes")
    options = parser.parse_args()
    payload = render()
    if options.export:
        sys.stdout.buffer.write(payload.encode())
    elif payload.encode() != (ROOT / "lib/practice.json").read_bytes():
        raise SystemExit("The bundled data differs. Check the pinned installation and settings.")
    else:
        print("60 fictional runs matched, including the Python starter and both fill assumptions.")
