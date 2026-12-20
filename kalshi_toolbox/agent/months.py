"""Check a series of normalized monthly activity ledgers without an account client.

Run ``python -m kalshi_toolbox.agent.months --demo`` for a fictional quarter.
Try --demo-conflict to see why a quiet month cannot reset request identity.
Try --demo-missing to omit the independent pages for that zero-fill month.
Inspect --example-month 2032-01 and --example-receipts 2032-01 (or 02 or 03).
To fix the intended account alias and inclusive UTC months before reviewing,
save a separate, private JSON plan. For the example copies the contents are
{"scope":"fiction","start":"2032-01","end":"2032-03"}. Use --directory LEDGERS
--receipts PAGES --plan-file PLAN instead of --start and --end. A matching
alias cannot authenticate the account or establish when the plan was written.
Keep copies outside the repository. Recheck the full range after corrections.
Never infer who placed an order from a receipt match or a balance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kalshi_toolbox.agent import activity, fill_audit, receipts
from kalshi_toolbox.agent.equity import ISSUES, ReviewError
from kalshi_toolbox.agent.month_examples import examples, receipt_examples
from kalshi_toolbox.utils.offline_args import Once, OptionsError, QuietParser
from kalshi_toolbox.utils.order_evidence import order_path_id
from kalshi_toolbox.utils.records import RecordError, stable_copy
from kalshi_toolbox.utils.strict_json import loads

_NOTE = (
    "Checks cover supplied account records only. Verify source completeness, "
    "marks and ownership independently."
)
_USAGE = "Choose one input and check the options with --help."


def _options(args: list[str]) -> argparse.Namespace:
    parser = QuietParser(
        prog="python -m kalshi_toolbox.agent.months",
        allow_abbrev=False,
        description="Check complete UTC activity ledgers in order. No credentials or network.",
        epilog=(
            "Use one YYYY-MM.jsonl copy per month, at most 60 consecutive months and "
            "8 MiB combined per directory. Include all manual activity, transfers, fees and marks. "
            "For a second check, include primary account fill pages even in quiet months. "
            "For the page format see python -m kalshi_toolbox.agent.receipts --help. "
            "Supplied request IDs are checked for conflicts only. After a correction, check the entire range again. "
            + _NOTE
        ),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Show a fictional three-month report.")
    mode.add_argument(
        "--demo-conflict",
        action="store_true",
        help="Reuse one request ID across two fictional orders and withhold the quarter.",
    )
    mode.add_argument(
        "--demo-missing",
        action="store_true",
        help="Withhold the fictional quarter when the quiet month lacks its fill pages.",
    )
    mode.add_argument(
        "--example-receipts",
        action=Once,
        metavar="YYYY-MM",
        help="Print the matching fictional fill pages for 2032-01, 2032-02 or 2032-03.",
    )
    mode.add_argument(
        "--example-month",
        action=Once,
        metavar="YYYY-MM",
        help="Print a fictional ledger for 2032-01, 2032-02 or 2032-03.",
    )
    mode.add_argument(
        "--directory",
        action=Once,
        metavar="COPY",
        help="Directory of private copies. Use --start and --end or a separate --plan-file.",
    )
    parser.add_argument(
        "--receipts",
        action=Once,
        metavar="PAGES",
        help="With --directory, compare independent YYYY-MM.jsonl fill pages for every month.",
    )
    parser.add_argument(
        "--plan-file",
        action=Once,
        metavar="PLAN",
        help=(
            "With --directory and --receipts, use a previously saved private UTF-8 JSON file "
            "instead of both date flags. Maximum 4096 bytes. Example with an opaque alias "
            'and inclusive months {"scope":"fiction","start":"2032-01","end":"2032-03"}. '
            "An alias cannot authenticate the source or prove when the plan was written."
        ),
    )
    parser.add_argument("--start", action=Once, metavar="YYYY-MM", help="First month to include.")
    parser.add_argument("--end", action=Once, metavar="YYYY-MM", help="Last month to include.")
    parser.add_argument(
        "--local-totals",
        action="store_true",
        help="Show private account totals and dates in a local terminal.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit a report or a fixed diagnostic as JSON."
    )
    opts = parser.parse_args(args)
    if opts.directory is not None:
        if not opts.directory.strip() or (
            opts.receipts is not None and not opts.receipts.strip()
        ):
            raise OptionsError
        if opts.plan_file is None:
            if not opts.start or not opts.end:
                raise OptionsError
        elif (
            not opts.plan_file.strip()
            or not opts.receipts
            or opts.start is not None
            or opts.end is not None
        ):
            raise OptionsError
    elif (
        opts.start is not None
        or opts.end is not None
        or opts.plan_file is not None
        or opts.local_totals
        or opts.receipts is not None
    ):
        raise OptionsError
    if (opts.example_month is not None or opts.example_receipts is not None) and opts.json:
        raise OptionsError
    return opts


def _withheld(reason: str) -> dict:
    note = {
        "input": "Supply stable, independent fill pages for each month without links.",
        "range": "Keep the entire set of fill pages within the size limit.",
        "pages": "Compare the original pages with the format in --example-receipts.",
        "identity": "Check market, order and request references across every month.",
    }.get(reason, receipts._HINTS.get(reason))
    if not note:
        reason, note = "input", "Check all saved receipt pages."
    return {"status": "withheld", "reason": "receipt_" + reason, "note": note}


def _checked(data: dict, *, source: str, totals: bool, receipts_matched: bool = False) -> dict:
    result = {"source": source, "status": "checked", "note": _NOTE}
    if receipts_matched:
        result.update(receipts="matched", coverage_verified=False)
    if totals:
        result.update(data)
    return result


def _paired(data: dict, ledgers: dict, pages: dict, *, source: str, totals: bool) -> dict:
    if ledgers.keys() != pages.keys():
        return _withheld("input")
    matched = fill_audit._compare_pairs((ledger, pages[name]) for name, ledger in ledgers.items())
    if matched["status"] != "matched":
        return _withheld(matched["reason"])
    return _checked(data, source=source, totals=totals, receipts_matched=True)


def _planned_period(raw: bytes) -> tuple[list[str], str]:
    try:
        plan = loads(raw.decode("utf-8-sig"))
        if type(plan) is not dict or plan.keys() != {"scope", "start", "end"}:
            raise ValueError
        scope = order_path_id(plan["scope"])
        return activity._month_names(plan["start"], plan["end"]), scope
    except (ValueError, TypeError, RecursionError):
        raise RecordError("Invalid reporting plan") from None


def _report(options: argparse.Namespace) -> dict:
    if options.demo or options.demo_conflict or options.demo_missing:
        files = examples()
        data = activity._review_months(files)
        pages = receipt_examples(conflict=options.demo_conflict)
        if options.demo_missing:
            pages = {month: text for month, text in pages.items() if month != "2032-02"}
        return _paired(data, files, pages, source="fictional", totals=True)

    if options.plan_file is None:
        return _local(options, activity._month_names(options.start, options.end))

    # Keep the plan open through both sets of copies. A replacement during
    # the read must withhold even an otherwise complete set of private totals.
    try:
        with stable_copy(Path(options.plan_file), 4096) as raw:
            names, scope = _planned_period(raw)
            result = _local(options, names, scope)
            if result["status"] == "checked":
                result["plan"] = "matched"
            return result
    except (OSError, RecordError):
        return {
            "status": "withheld",
            "reason": "plan_input",
            "note": "Check the stable plan file, account alias and inclusive UTC month range.",
        }


def _local(options: argparse.Namespace, names: list[str], scope: str | None = None) -> dict:
    with activity._month_copies(Path(options.directory), names) as files:
        data = activity._review_months(files, expected_scope=scope)
        if options.receipts is None:
            return _checked(data, source="local", totals=options.local_totals)
        try:
            with activity._month_copies(Path(options.receipts), names) as pages:
                return _paired(data, files, pages, source="local", totals=options.local_totals)
        except ReviewError as issue:
            return _withheld("range" if issue.code == "ledger_range" else "input")


def _text(report: dict) -> str:
    if report["status"] != "checked":
        return f"Withheld ({report['reason']}). {report['note']}"
    lines = [f"Checked · {report['source']} activity", report["note"]]
    if "plan" in report:
        lines.append("Account alias and months matched the supplied plan. Source unverified.")
    if "receipts" in report:
        lines.append("Supplied fill receipts matched across the full period. Coverage unverified.")
    if "totals" in report:
        lines.extend(["", "Period    Net P&L (USD)  Linked return %  Peak drawdown %"])
        for label, values in [*report["months"].items(), ("All", report["totals"])]:
            lines.append(
                f"{label:<8} {values['net_pnl_usd']:>14} "
                f"{values['time_weighted_return_pct']:>16} "
                f"{values['max_observed_drawdown_pct']:>16}"
            )
        lines.append("Drawdown uses observed checkpoints only. The total retains earlier peaks.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        opts = _options(args)
        if opts.example_month is not None or opts.example_receipts is not None:
            if opts.example_month is not None:
                example = examples().get(opts.example_month)
            else:
                example = receipt_examples().get(opts.example_receipts)
            if example is None:
                raise OptionsError
            print(example, end="")
            return 0
        report = _report(opts)
    except OptionsError:
        report = {"status": "withheld", "reason": "options", "note": _USAGE}
    except ReviewError as error:
        code = error.code if error.code in ISSUES else "ledger_input"
        report = {"status": "withheld", "reason": code, "note": ISSUES[code]}
    except Exception:
        report = {"status": "withheld", "reason": "ledger_input", "note": ISSUES["ledger_input"]}
    print(json.dumps(report, sort_keys=True) if "--json" in args else _text(report))
    return 0 if report["status"] == "checked" else 2


if __name__ == "__main__":
    raise SystemExit(main())
