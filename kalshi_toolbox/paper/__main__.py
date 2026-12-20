"""Run or compare paper rules on fictional markets or local JSONL records.

No keys, account, network access, strategy imports or live orders.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from kalshi_toolbox.paper import records
from kalshi_toolbox.paper.study import Limits, evaluate, synthetic
from kalshi_toolbox.workbench import RULE, SAMPLE


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="use 48 fictional markets")
    source.add_argument("--books", type=Path, help="local chronological order books (JSONL)")
    parser.add_argument(
        "--forecasts", type=Path, help="timestamped YES percentages for local books"
    )
    parser.add_argument("--outcomes", type=Path, help="binary settlements for local books")
    parser.add_argument("--rule", type=Path, help="JSON rule from the builder (default Buy YES)")
    parser.add_argument("--compare", type=Path, help="second rule for the same input")
    parser.add_argument(
        "--sample", type=int, choices=range(1, 7), help="override demo sample for both rules"
    )
    parser.add_argument("--cash-cents", type=int, default=Limits.cash, help="starting paper cash")
    parser.add_argument(
        "--order-cents", type=int, default=Limits.per_order, help="maximum fill cost including fee"
    )
    parser.add_argument(
        "--event-cents",
        type=int,
        default=Limits.per_event,
        help="maximum outstanding cost per event",
    )
    parser.add_argument(
        "--max-age", type=int, default=Limits.forecast_age, help="maximum forecast age in seconds"
    )
    parser.add_argument(
        "--json", action="store_true", help="emit aggregate JSON on standard output"
    )
    parser.add_argument(
        "--decisions", action="store_true", help="include private decision details in JSON"
    )
    return parser


def run(args) -> dict:
    if args.demo and (args.forecasts or args.outcomes):
        raise ValueError("Local records require --books")
    if args.books and args.sample:
        raise ValueError("Use --sample only with --demo")
    if args.decisions and not args.json:
        raise ValueError("Detailed output requires --json")
    rule, sample = records.load_rule(args.rule) if args.rule else (RULE, SAMPLE)
    limits = Limits(args.cash_cents, args.order_cents, args.event_cents, args.max_age)
    if args.demo:
        sample = args.sample or sample
        inputs = synthetic(sample)
    else:
        sample = None
        inputs = (
            records.load_rows(args.books, records.snapshot),
            records.load_rows(args.forecasts, records.forecast) if args.forecasts else [],
            records.load_rows(args.outcomes, records.outcome) if args.outcomes else [],
        )
    if args.compare:
        second, other_sample = records.load_rule(args.compare)
        if sample and not args.sample and sample != other_sample:
            raise ValueError("The demo samples differ. Pick one for both with --sample")
    result = evaluate(*inputs, rule=rule, limits=limits)
    report = {
        "source": "fictional" if args.demo else "local",
        "sample": sample,
        "limits": asdict(limits),
        "rule": asdict(rule),
        "summary": result.summary,
    }
    if args.decisions:
        report["rows"] = result.rows
    if args.compare:
        other = evaluate(*inputs, rule=second, limits=limits)
        left, right = result.summary["net_cents"], other.summary["net_cents"]
        report["comparison_rule"] = asdict(second)
        report["comparison"] = other.summary
        report["net_difference_cents"] = None if left is None or right is None else left - right
        if args.decisions:
            report["comparison_rows"] = other.rows
    return report


def _amount(cents: int | None) -> str:
    return "withheld" if cents is None else f"{cents}¢"


def _count(n: int, name: str) -> str:
    return f"{n} {name}{'s' if n != 1 else ''}"


def _print_summary(title: str, summary: dict):
    s = summary
    print(
        f"{title} · {_count(s['trades'], 'trade')} in {_count(s['traded_events'], 'event')} · net {_amount(s['net_cents'])}"
    )
    print(
        f"  {_count(s['snapshots'], 'snapshot')} · {s['adjusted_books']} rounded to the simulation grid"
    )
    print("  " + ", ".join(f"{k} {v}" for k, v in sorted(s["reasons"].items())))
    print(
        f"  Fees {s['fees_cents']}¢ · forecasts {s['forecast_cost_cents']}¢ · "
        f"realized drawdown {s['realized_drawdown_cents']}¢"
    )
    print(f"  Without best event {_amount(s['without_best_event_cents'])}")
    if s["open_positions"]:
        print(f"  Pending {s['open_positions']} · at cost {s['open_at_cost_cents']}¢")
    if s["scored_markets"]:
        print(
            f"  Brier score on {_count(s['scored_markets'], 'market')} · forecast {s['forecast_brier']} · "
            f"midpoint {s['midpoint_brier']}"
        )


def main():
    parser = _parser()
    args = parser.parse_args()
    try:
        report = run(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, allow_nan=False, sort_keys=True))
        return
    label = f"Fictional sample {report['sample']}" if args.demo else "Local records"
    print(f"{label} · paper only")
    _print_summary("A", report["summary"])
    if "comparison" in report:
        _print_summary("B", report["comparison"])
        print(f"A minus B {_amount(report['net_difference_cents'])}")


if __name__ == "__main__":
    main()
