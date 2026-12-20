"""Check a series of normalized monthly activity ledgers without an account client.

Run ``python -m kalshi_toolbox.agent.months --demo`` for a fictional quarter.
Use --example-month 2032-01 (or 02 or 03) to inspect a JSONL example. Keep
independent monthly copies outside the repository. Check the whole affected
range again after any correction. Never infer who made a trade from a balance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kalshi_toolbox.agent import activity
from kalshi_toolbox.agent.equity import ISSUES, ReviewError
from kalshi_toolbox.agent.month_examples import examples

_NOTE = (
    "Checks cover supplied account records only. Verify source completeness, "
    "marks and ownership independently."
)
_USAGE = "Choose one input and check the options with --help."


class _OptionsError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # Even the standard usage error can echo a private directory name.
        raise _OptionsError


class _Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            raise _OptionsError
        setattr(namespace, self.dest, values)


def _options(args: list[str]) -> argparse.Namespace:
    parser = _Parser(
        prog="python -m kalshi_toolbox.agent.months",
        allow_abbrev=False,
        description="Check complete UTC activity ledgers in order. No credentials or network.",
        epilog=(
            "Use one YYYY-MM.jsonl copy per month, at most 60 consecutive months and "
            "8 MiB combined. Include all manual activity, transfers, fees and marks. "
            "After a correction, check the entire range again. " + _NOTE
        ),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Show a fictional three-month report.")
    mode.add_argument(
        "--example-month",
        action=_Once,
        metavar="YYYY-MM",
        help="Print a fictional ledger for 2032-01, 2032-02 or 2032-03.",
    )
    mode.add_argument(
        "--directory",
        action=_Once,
        metavar="COPY",
        help="Directory of private copies. Requires --start and --end.",
    )
    parser.add_argument("--start", action=_Once, metavar="YYYY-MM", help="First month to include.")
    parser.add_argument("--end", action=_Once, metavar="YYYY-MM", help="Last month to include.")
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
        if not opts.directory.strip() or not opts.start or not opts.end:
            raise _OptionsError
    elif opts.start is not None or opts.end is not None or opts.local_totals:
        raise _OptionsError
    if opts.example_month is not None and opts.json:
        raise _OptionsError
    return opts


def _report(options: argparse.Namespace) -> dict:
    if options.demo:
        files = examples()
        data = activity._review_months(list(files), files.__getitem__)
        source = "fictional"
    else:
        data = activity.review_months(Path(options.directory), start=options.start, end=options.end)
        source = "local"
    result = {"source": source, "status": "checked", "note": _NOTE}
    if options.demo or options.local_totals:
        result.update(data)
    return result


def _text(report: dict) -> str:
    if report["status"] != "checked":
        return f"Withheld ({report['reason']}). {report['note']}"
    lines = [f"Checked · {report['source']} activity", report["note"]]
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
        if opts.example_month is not None:
            example = examples().get(opts.example_month)
            if example is None:
                raise _OptionsError
            print(example, end="")
            return 0
        report = _report(opts)
    except _OptionsError:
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
