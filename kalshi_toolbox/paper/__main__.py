"""Run or compare paper rules on fictional markets or local JSONL records.

No keys, account, network access, strategy imports or live orders.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from kalshi_toolbox.paper import records
from kalshi_toolbox.paper.attribution import explain_gap
from kalshi_toolbox.paper.books import BOOK_ISSUES
from kalshi_toolbox.paper.forecasts import RequestLog
from kalshi_toolbox.paper.holdout import check_holdout
from kalshi_toolbox.paper.study import Limits, compare_forecasts, differences, evaluate, synthetic
from kalshi_toolbox.workbench import RULE, SAMPLE


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="use 48 fictional markets")
    source.add_argument("--books", type=Path, help="local chronological order books (JSONL)")
    source.add_argument("--score", type=Path, help="score a frozen receipt without rerunning a strategy")
    parser.add_argument("--freeze", type=Path, help="save simulated fills before all markets close")
    parser.add_argument("--sha256", help="original SHA-256 printed by --freeze, required with --score")
    primary = parser.add_mutually_exclusive_group()
    primary.add_argument("--forecasts", type=Path, help="timestamped YES percentages for local books")
    primary.add_argument(
        "--requests", type=Path, help="itemized forecast attempts, replacing per-quote charges"
    )
    parser.add_argument("--outcomes", type=Path, help="binary settlements for local books")
    parser.add_argument("--rule", type=Path, help="JSON rule from the builder (default Buy YES)")
    parser.add_argument("--compare", type=Path, help="second rule for the same input")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--compare-requests", type=Path, help="itemized forecast attempts for B"
    )
    comparison.add_argument(
        "--compare-forecasts",
        type=Path,
        help="local forecasts for B, using A's forecast rule unless --compare is set",
    )
    split = parser.add_mutually_exclusive_group()
    split.add_argument(
        "--walk-forward", type=int, metavar="WINDOWS",
        help="compare past winners with fixed A on a warmup and at least two test windows",
    )
    split.add_argument(
        "--holdout-pct",
        type=int,
        metavar="PERCENT",
        help="reserve the latest percentage of new events and stress entry prices",
    )
    split.add_argument(
        "--holdout-from",
        metavar="TIME",
        help="test new events from an ISO timestamp with a timezone",
    )
    parser.add_argument(
        "--settlement-delay-minutes", type=int, metavar="MINUTES",
        help="replay the holdout with every payout and release delayed by this many minutes",
    )
    parser.add_argument(
        "--sample", type=int, choices=range(1, 7), help="override demo sample for both rules"
    )
    parser.add_argument("--cash-cents", type=int, help="starting paper cash")
    parser.add_argument(
        "--order-cents", type=int, help="maximum fill cost including fee"
    )
    parser.add_argument(
        "--event-cents",
        type=int,
        help="maximum outstanding cost per event",
    )
    parser.add_argument(
        "--max-age", type=int, help="maximum forecast age in seconds"
    )
    parser.add_argument(
        "--json", action="store_true", help="emit aggregate JSON on standard output"
    )
    parser.add_argument(
        "--decisions", action="store_true", help="include private decision details in JSON"
    )
    parser.add_argument(
        "--explain", action="store_true",
        help="attribute a comparison or holdout stress to fills, prices and costs",
    )
    return parser


def _source(forecasts, requests):
    if requests:
        return RequestLog(tuple(records.load_rows(requests, records.request)))
    return records.load_rows(forecasts, records.forecast) if forecasts else []


def run(args) -> dict:
    a = args.forecasts or args.requests
    b = args.compare_forecasts or args.compare_requests
    overrides = {"cash": args.cash_cents, "per_order": args.order_cents,
                 "per_event": args.event_cents, "forecast_age": args.max_age}
    supplied = {k: v for k, v in overrides.items() if v is not None}
    walk = args.walk_forward is not None
    split = walk or args.holdout_pct is not None or args.holdout_from is not None
    if args.settlement_delay_minutes is not None and (walk or not split):
        raise ValueError("Use --settlement-delay-minutes with --holdout-pct or --holdout-from")
    if args.score:
        if not args.sha256 or any((args.freeze, a, b, args.rule, args.compare, args.sample,
                                   supplied, split, args.decisions, args.explain)):
            raise ValueError("Use --score with --sha256 and optionally --outcomes and --json only")
        from kalshi_toolbox.paper.forward import score

        outcomes = records.load_rows(args.outcomes, records.outcome) if args.outcomes else []
        return score(args.score, args.sha256, outcomes)
    if args.sha256 is not None:
        raise ValueError("Use --sha256 only with --score")
    if args.freeze and (args.demo or args.outcomes or split or args.decisions or args.explain):
        raise ValueError("Use --freeze with local books before settlement and without holdout options")
    if args.explain and not (b or args.compare or args.holdout_pct is not None or args.holdout_from):
        raise ValueError("Use --explain with a comparison or holdout window")
    if args.demo and (a or b or args.outcomes):
        raise ValueError("Local records require --books")
    if args.books and args.sample:
        raise ValueError("Use --sample only with --demo")
    if args.decisions and not args.json:
        raise ValueError("Detailed output requires --json")
    rule, sample = records.load_rule(args.rule) if args.rule else (RULE, SAMPLE)
    if walk and (not args.compare or b or args.decisions or args.explain):
        raise ValueError("Use --walk-forward with --compare, one shared source and aggregate output")
    if args.requests and rule.method != "forecast" and not walk:
        raise ValueError("Use --requests with a forecast rule")
    limits = Limits(**supplied)
    if args.demo:
        sample = args.sample or sample
        inputs = synthetic(sample)
    else:
        sample = None
        inputs = (
            records.load_rows(args.books, records.snapshot),
            _source(args.forecasts, args.requests),
            records.load_rows(args.outcomes, records.outcome) if args.outcomes else [],
        )
    second = None
    if args.compare:
        second, other_sample = records.load_rule(args.compare)
        if sample and not args.sample and sample != other_sample:
            raise ValueError("The demo samples differ. Pick one for both with --sample")
    alternate = None
    if b:
        second = second or rule
        if not a or rule.method != "forecast" or second.method != "forecast":
            raise ValueError(
                "Provide a source and a forecast rule for both A and B"
            )
        alternate = _source(args.compare_forecasts, args.compare_requests)
    if args.freeze:
        from kalshi_toolbox.paper.forward import freeze

        return freeze(args.freeze, inputs[0], inputs[1], rule=rule, other=second,
                      other_forecasts=alternate, limits=limits)
    if walk:
        from kalshi_toolbox.paper.windows import walk_forward

        return {
            "source": "fictional" if args.demo else "local", "sample": sample,
            "limits": asdict(limits), "rule": asdict(rule), "comparison_rule": asdict(second),
            **walk_forward(*inputs, rule=rule, other=second, windows=args.walk_forward, limits=limits),
        }
    if split:
        if args.decisions:
            raise ValueError("Holdout checks produce aggregates only. Omit --decisions")
        cutoff = records._when(args.holdout_from) if args.holdout_from is not None else None
        return {
            "source": "fictional" if args.demo else "local",
            "sample": sample,
            "limits": asdict(limits),
            **check_holdout(
                *inputs,
                rule=rule,
                other=second,
                other_forecasts=alternate,
                percent=args.holdout_pct,
                cutoff=cutoff,
                limits=limits,
                explain=args.explain,
                settlement_delay_minutes=args.settlement_delay_minutes,
            ),
        }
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
    if second is not None:
        right_inputs = inputs
        if alternate is not None:
            books, forecasts, outcomes = inputs
            report["paired_forecasts"] = compare_forecasts(
                books, forecasts, alternate, outcomes, limits=limits
            )
            right_inputs = books, alternate, outcomes
        other = evaluate(*right_inputs, rule=second, limits=limits)
        report["comparison_rule"] = asdict(second)
        report["comparison"] = other.summary
        report.update(differences(result, other))
        if args.explain:
            report["gap_breakdown"] = explain_gap(result, other, inputs[2])
        if args.decisions:
            report["comparison_rows"] = other.rows
    return report


def _amount(cents: int | None) -> str:
    return "withheld" if cents is None else f"{cents}¢"


def _count(n: int, name: str) -> str:
    return f"{n} {name}{'s' if n != 1 else ''}"


def _dollars(micros: int) -> str:
    whole, fraction = divmod(abs(micros), 1_000_000)
    return f"{'-' if micros < 0 else ''}${whole}.{fraction:06}"


def _print_requests(s: dict):
    if s.get("billing") == "per_request":
        print(
            f"  {_count(s['requests'], 'request')} · {s['unanswered_requests']} unanswered · "
            f"{_dollars(s['forecast_cost_microusd'])} recorded costs replace per-quote charges"
        )
        if s["net_microusd"] is not None and s["net_microusd"] % 10000:
            print(f"  Before cent rounding {_dollars(s['net_microusd'])} net")


def _print_capital(s: dict, *, limits: bool = False):
    print(
        f"  Peak committed {s['peak_open_cost_cents']}¢ · largest event {s['peak_event_cost_cents']}¢"
    )
    print(
        f"  Realized drawdown {s['realized_drawdown_cents']}¢ · "
        f"zero-payout drawdown {s['zero_payout_drawdown_cents']}¢"
    )
    if limits:
        names = (("cash", "cash"), ("order_cap", "order cap"), ("event_cap", "event cap"),
                 ("forecast_budget", "forecast budget"))
        blocked = [f"{name} {s['reasons'][key]}" for key, name in names if s["reasons"].get(key)]
        if blocked:
            print("  Quotes blocked by " + " · ".join(blocked))


def _print_summary(title: str, summary: dict):
    s = summary
    print(
        f"{title} · {_count(s['trades'], 'trade')} in {_count(s['traded_events'], 'event')} · net {_amount(s['net_cents'])}"
    )
    print(
        f"  {_count(s['snapshots'], 'snapshot')} · {s['adjusted_books']} rounded to the simulation grid · "
        f"{_count(s['contracts'], 'contract')} filled"
    )
    print("  " + ", ".join(f"{k} {v}" for k, v in sorted(s["reasons"].items())))
    if issues := s.get("book_issues"):
        usable = s["snapshots"] - sum(issues.values())
        detail = ", ".join(f"{count} {BOOK_ISSUES[code]}" for code, count in sorted(issues.items()))
        print(f"  Supported two-sided books {usable}/{s['snapshots']} · {detail}")
    print(
        f"  Fees {s['fees_cents']}¢ · forecasts {s['forecast_cost_cents']}¢"
    )
    _print_capital(s)
    _print_requests(s)
    print(f"  Without best event {_amount(s['without_best_event_cents'])}")
    if s["open_positions"]:
        print(f"  Pending {s['open_positions']} · at cost {s['open_at_cost_cents']}¢")
    if s["scored_markets"]:
        print(
            f"  Brier score on {_count(s['scored_markets'], 'market')} · forecast {s['forecast_brier']} · "
            f"midpoint {s['midpoint_brier']}"
        )


def _print_pair(report: dict):
    if "paired_forecasts" not in report:
        return
    scores = report["paired_forecasts"]
    print(
        f"  Forecast coverage · Matched {scores['matched_markets']} · A only {scores['a_only']} · "
        f"B only {scores['b_only']} · different times {scores['different_times']} · "
        f"neither {scores['neither']}"
    )
    if not scores["scored_markets"]:
        print("  No settled matches. Paired scores withheld.")
        return
    print(
        f"  Matched Brier on {_count(scores['scored_markets'], 'market')} in "
        f"{_count(scores['scored_events'], 'event')} (lower is better) · "
        f"A {scores['a_brier']} · B {scores['b_brier']} · midpoint {scores['midpoint_brier']}"
    )


def _print_breakdown(label: str, gap: dict | None):
    if gap is None:
        print(f"  {label} breakdown withheld until both runs settle")
        return
    print(
        f"  {label} {gap['net_cents']:+d}¢ · {gap['common_contracts']} shared contracts "
        f"({gap['retimed_contracts']} filled at different times) · price {gap['price_cents']:+d}¢"
    )
    print(
        f"    {gap['added_contracts']} added {gap['added_gross_cents']:+d}¢ · "
        f"{gap['removed_contracts']} removed {gap['removed_gross_cents']:+d}¢ · "
        f"fees {gap['fee_effect_cents']:+d}¢ · forecasts {gap['forecast_effect_cents']:+d}¢"
    )
    if gap["switched_markets"]:
        print(f"    Opposite sides on {_count(gap['switched_markets'], 'market')} count as removed and added")
    if gap["forecast_effect_microusd"] != gap["forecast_effect_cents"] * 10000:
        print(f"    Before cent rounding {_dollars(gap['net_microusd'])} difference")


def _print_holdout(report: dict):
    split = report["split"]
    print(f"Cutoff {split['cutoff']} · fresh paper cash for each run")
    print(f"Excluded {split['omitted_later_snapshots']} later snapshots of earlier events")
    cases = [("Earlier", report["earlier"]), ("Holdout", report["holdout"])]
    if late := report.get("delayed"):
        print("Zero-payout drawdown assumes every open position loses at once.")
        cases.append((f"Holdout · settlement +{late['minutes']} min", late))
    cases.extend((f"Holdout +{r['extra_move_cents']}¢", r) for r in report["stress"])
    for name, item in cases:
        count = item["summary"]["events"]
        print(f"\n{name} · {_count(count, 'event')}")
        for key, label in (("summary", "A"), ("comparison", "B")):
            if key not in item:
                continue
            s = item[key]
            print(
                f"  {label}  {_count(s['trades'], 'trade')} · {_count(s['contracts'], 'contract')} · "
                f"net {_amount(s['net_cents'])} · "
                f"fees {s['fees_cents']}¢ · forecasts {s['forecast_cost_cents']}¢ · "
                f"without best event {_amount(s['without_best_event_cents'])}"
            )
            if late and (item is report["holdout"] or item is late):
                _print_capital(s, limits=True)
            _print_requests(s)
            if s["open_positions"]:
                print(f"     {_count(s['open_positions'], 'open position')} · net withheld")
        if "comparison" in item:
            print(
                f"  A minus B {_amount(item['net_difference_cents'])} · "
                f"without best event for A minus B {_amount(item['difference_without_best_event_cents'])}"
            )
        if "gap_breakdown" in item:
            _print_breakdown("A vs B", item["gap_breakdown"])
        for label, gap in item.get("change_from_holdout", {}).items():
            _print_breakdown(label + " vs holdout", gap)
        _print_pair(item)
    for extra in report["skipped_extra_moves_cents"]:
        print(f"Holdout +{extra}¢ skipped because a total move would exceed 10¢")


def _print_windows(report):
    warmup = report["warmup"]
    print(f"Warmup · {_count(warmup['events'], 'event')} · A {_amount(warmup['a_cents'])} · "
          f"B {_amount(warmup['b_cents'])} · monitoring {_amount(warmup['monitoring_cents'])}")
    print("A is fixed. Choose B only when it led in completed prior windows.")
    print("Each window starts with fresh cash. The choice pays for monitoring both rules.")
    print("Window   Events   Prior B−A   Pick     A net     B net    Selected")
    for i, row in enumerate(report["windows"], 1):
        prior = "none" if row["prior_gap_cents"] is None else _amount(row["prior_gap_cents"])
        print(f"{i:>6}   {row['events']:>6}   {prior:>9}   {row['choice']:>4}   "
              f"{_amount(row['a_cents']):>7}   {_amount(row['b_cents']):>7}   "
              f"{_amount(row['selected_cents']):>9}")
    if report["missing"]:
        print(f"{_count(report['missing'], 'outcome')} pending. Combined totals withheld.")
        return
    summary = report["summary"]
    print(f"Selected {_amount(summary['selected_cents'])} · fixed A {_amount(summary['baseline_cents'])} · "
          f"gap {_amount(summary['gap_cents'])} · monitoring {_amount(summary['monitoring_cents'])} included")
    for row in [summary, *report["stress"]]:
        print(f"+{row['extra_cents']}¢ move · gap after setup {_amount(row['gap_after_setup_cents'])} · "
              f"without best event {_amount(row['gap_after_setup_without_best_event_cents'])}")
    for move in report["skipped_extra_cents"]:
        print(f"+{move}¢ move unavailable. A rule would exceed 10¢ of adverse movement.")


def _print_forward(report):
    label = "Fictional" if report["source"] == "fictional" else "Local records"
    print(f"{label} · paper only · {_count(report['markets'], 'market')} · {_count(report['events'], 'event')}")
    if "sha256" in report:
        for name, summary in report["entries"].items():
            print(f"{name} · {_count(summary['contracts'], 'contract')} · "
                  f"{summary['open_at_cost_cents']}¢ committed including fees · "
                  f"forecasts {_dollars(summary['forecast_cost_microusd'])}")
        print(f"Recorded {report['scenarios']} price scenarios. Keep this SHA-256 separately.")
        print(report["sha256"])
        return
    if report["missing"]:
        print(f"{_count(report['missing'], 'outcome')} pending. All totals withheld.")
        return
    for row in report["scenarios"]:
        line = f"+{row['extra_cents']}¢ move · A net {_amount(row['A']['net_cents'])}"
        if "B" in row:
            line += f" · B net {_amount(row['B']['net_cents'])}"
            line += f" · A minus B {_amount(row['net_difference_cents'])}"
            line += f" · gap without best event {_amount(row['difference_without_best_event_cents'])}"
        else:
            line += f" · without best event {_amount(row['A']['without_best_event_cents'])}"
        print(line)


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
    if args.freeze or args.score:
        _print_forward(report)
        return
    label = f"Fictional sample {report['sample']}" if args.demo else "Local records"
    print(f"{label} · paper only")
    if "windows" in report:
        _print_windows(report)
        return
    if "split" in report:
        _print_holdout(report)
        return
    _print_summary("A", report["summary"])
    if "comparison" in report:
        _print_summary("B", report["comparison"])
        print(f"A minus B {_amount(report['net_difference_cents'])}")
        if "gap_breakdown" in report:
            _print_breakdown("A vs B", report["gap_breakdown"])
        _print_pair(report)


if __name__ == "__main__":
    main()
