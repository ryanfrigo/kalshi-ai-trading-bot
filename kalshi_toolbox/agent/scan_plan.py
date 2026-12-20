"""Estimate a model bill before running a scan. Offline, with no ledger access.

Run ``python -BS -m kalshi_toolbox.agent.scan_plan --demo`` for a fictional
30-day example or ``--help`` for the JSON format. This calculator neither
runs a scan nor enforces spending. The optional net amount is a simulation
after trading fees and before model costs. Hold its fills fixed.
"""

from __future__ import annotations

import argparse
import json
import sys

from kalshi_toolbox.utils.balances import fixed_amount
from kalshi_toolbox.utils.offline_args import OptionsError, QuietParser
from kalshi_toolbox.utils.strict_json import loads

_DEMO = {
    "days": 30,
    "markets_per_scan": 20,
    "scans_per_day": 12,
    "extra_percent": 19,
    "call_price_usd": "0.007",
    "daily_budget_usd": "2",
    "simulated_net_usd": "53.41",
}
_NOTE = (
    "Estimate only. One call per market plus extra attempts rounded up each day. "
    "The full bill applies even over budget. No scans, provider requests or orders."
)
_SCALE = 1_000_000


def _micros(raw: object, *, signed: bool = False) -> int:
    if type(raw) is not str:
        raise ValueError("Expected a USD string")
    negative = signed and raw.startswith("-")
    number = fixed_amount(raw[1:] if negative else raw)
    # The shared parser allows at most six places. Avoid the host's rounding.
    n, d = number.as_integer_ratio()
    return (-n if negative else n) * _SCALE // d


def _usd(micros: int) -> str:
    dollars, fraction = divmod(abs(micros), _SCALE)
    return f"{'-' if micros < 0 else ''}{dollars}.{fraction:06d}"


def _count(value: object, minimum: int, maximum: int = 1_000_000) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("Invalid schedule")
    return value


def estimate(plan: object) -> dict:
    """Calculate the whole planned cost and two independent daily scan limits."""
    if type(plan) is not dict or (plan.keys() | {"simulated_net_usd"} != _DEMO.keys()):
        raise ValueError("Supply the full schedule and both rates")
    days = _count(plan["days"], 1)
    markets = _count(plan["markets_per_scan"], 1)
    scans = _count(plan["scans_per_day"], 0)
    extra = _count(plan["extra_percent"], 0, 100)
    price = _micros(plan["call_price_usd"])
    if price == 0:
        raise ValueError("Use a positive call price")
    budget = _micros(plan["daily_budget_usd"])
    base = markets * scans
    additional = (base * extra + 99) // 100
    calls = base + additional
    daily = calls * price
    cost = daily * days

    def limit(available: int, duration: int) -> int:
        # ceil(scans * markets * (100 + extra) / 100) <= whole calls.
        whole_calls = available // (duration * price)
        return whole_calls * 100 // (markets * (100 + extra))

    report: dict[str, int | str | None] = {
        "source": "scenario",
        "status": "within_budget" if daily <= budget else "over_budget",
        "days": days,
        "markets_per_scan": markets,
        "scans_per_day": scans,
        "extra_percent": extra,
        "base_calls_per_day": base,
        "extra_calls_per_day": additional,
        "calls_per_day": calls,
        "total_calls": calls * days,
        "call_price_usd": _usd(price),
        "daily_cost_usd": _usd(daily),
        "daily_budget_usd": _usd(budget),
        "budget_left_usd": _usd(budget - daily),
        "budget_scans_per_day": limit(budget, 1),
        "run_cost_usd": _usd(cost),
        "note": _NOTE,
    }
    if "simulated_net_usd" in plan:
        net = _micros(plan["simulated_net_usd"], signed=True)
        report.update(
            simulated_net_usd=_usd(net),
            adjusted_net_usd=_usd(net - cost),
            covered_scans_per_day=limit(net, days) if net >= 0 else None,
        )
    return report


def _text(report: dict) -> str:
    if report["status"] == "withheld":
        return str(report["note"])
    title = "Fictional example" if report["source"] == "fictional" else "Scenario"
    state = "over budget" if report["status"] == "over_budget" else "within budget"
    lines = [
        f"{title} · {state} · {report['scans_per_day']} scans per day · {report['days']} days",
        f"Calls per day  {report['calls_per_day']} including {report['extra_calls_per_day']} extra",
        f"Daily cost (USD)  {report['daily_cost_usd']} of {report['daily_budget_usd']}",
        f"Budget left (USD)  {report['budget_left_usd']}",
        f"Scans per day within budget  {report['budget_scans_per_day']}",
        f"Full cost (USD)  {report['run_cost_usd']}",
    ]
    if "adjusted_net_usd" in report:
        covered = report["covered_scans_per_day"]
        lines.extend(
            [
                f"Simulated net before model costs (USD)  {report['simulated_net_usd']}",
                f"Simulated net after model costs (USD)  {report['adjusted_net_usd']}",
                "Scans per day covered by the simulation  "
                + (str(covered) if covered is not None else "none, already negative"),
            ]
        )
    return "\n".join([*lines, report["note"]])


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    parser = QuietParser(
        prog="python -m kalshi_toolbox.agent.scan_plan",
        allow_abbrev=False,
        description="Estimate model costs offline. Keep scenario inputs and output local.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example JSON for --stdin (UTF-8, up to 4096 bytes)\n"
            + json.dumps(_DEMO, indent=2)
            + "\nSupply USD strings with up to six decimal places. A positive call price is required.\n"
            "Use whole counts up to 1,000,000. Days and markets must be positive.\n"
            "Use 0 to 100 for extra_percent. Only simulated_net_usd is optional.\n"
            "Enter a simulated result after trading fees and before model costs.\n"
            "Exit 0 within daily budget, 1 over it, 2 withheld. Profit is a separate check."
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Use the fictional example.")
    source.add_argument("--stdin", action="store_true", help="Read one JSON object from stdin.")
    parser.add_argument("--json", action="store_true", help="Return amounts as exact USD strings.")
    try:
        options = parser.parse_args(args)
        if options.demo:
            report = dict(estimate(_DEMO), source="fictional")
        else:
            stream = getattr(sys.stdin, "buffer", None)
            if stream is None:
                raise ValueError
            raw = stream.read(4097)
            if not isinstance(raw, bytes) or len(raw) > 4096:
                raise ValueError
            report = estimate(loads(raw.decode("utf-8")))
    except (OptionsError, ValueError, RecursionError, OSError):
        report = {
            "status": "withheld",
            "note": "Estimate withheld. Check the schedule, units and input format with --help.",
        }
    print(json.dumps(report, sort_keys=True) if "--json" in args else _text(report))
    return {"within_budget": 0, "over_budget": 1, "withheld": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
