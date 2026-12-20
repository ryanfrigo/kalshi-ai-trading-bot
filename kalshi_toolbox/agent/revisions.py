"""Compare two complete versions of a monthly account report without writing a file.

Run ``python -BS -m kalshi_toolbox.agent.revisions --demo`` to change one
fictional mark. Run with --help for the private folder format. No network,
account client or credentials. Keep the original and corrected sources.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

from kalshi_toolbox.agent import activity, months
from kalshi_toolbox.agent.equity import ReviewError
from kalshi_toolbox.agent.month_examples import examples, receipt_examples
from kalshi_toolbox.utils.offline_args import Once, OptionsError, QuietParser
from kalshi_toolbox.utils.strict_json import loads

_FIXED = {
    "net_pnl_usd": "Net P&L (USD)",
    "time_weighted_return_pct": "Time-weighted return (%)",
    "max_observed_drawdown_pct": "Drawdown (%)",
}
_ISSUES = {
    "options": "Use --demo or provide both pairs of folders and the same date range. See --help.",
    "same": "Use distinct snapshots. Comparing a pair of folders to itself cannot detect changes.",
    "scope": "Check that both reports use the same account label and valuation policy.",
    "receipts": "Check independent fill pages for both copies, including months without fills.",
    "input": "Check both complete sets of stable monthly files with the months command.",
}
_NOTE = (
    "Keep both copies. Verify coverage, marks and ownership independently. "
    "Review all edits, even if the displayed figures agree."
)


def _options(args: list[str]) -> argparse.Namespace:
    parser = QuietParser(
        prog="python -m kalshi_toolbox.agent.revisions",
        allow_abbrev=False,
        description="Compare the same UTC months before and after a correction. No network or keys.",
        epilog=(
            "Each folder needs a YYYY-MM.jsonl file for every requested month. "
            "Use the formats from kalshi_toolbox.agent.months. Up to 60 months and "
            "8 MiB per folder. The comparison includes whitespace and ignores an initial UTF-8 "
            "byte order mark. Exit 0 for unchanged, 1 for changed, 2 for withheld. "
            "A match cannot verify the account or the original data."
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Correct one fictional interim mark.")
    source.add_argument(
        "--before",
        action=Once,
        nargs=2,
        metavar=("LEDGERS", "RECEIPTS"),
        help="Original ledger folder and its independent fill pages.",
    )
    parser.add_argument(
        "--after",
        action=Once,
        nargs=2,
        metavar=("LEDGERS", "RECEIPTS"),
        help="Revised pair of folders in the same order.",
    )
    parser.add_argument("--start", action=Once, metavar="YYYY-MM")
    parser.add_argument("--end", action=Once, metavar="YYYY-MM")
    parser.add_argument(
        "--local-totals", action="store_true", help="Show private periods and figures locally."
    )
    parser.add_argument("--json", action="store_true")
    opts = parser.parse_args(args)
    if opts.demo:
        if opts.after or opts.start is not None or opts.end is not None or opts.local_totals:
            raise OptionsError
    elif not (
        opts.after and opts.start and opts.end and all(s.strip() for s in opts.before + opts.after)
    ):
        raise OptionsError
    return opts


def _withheld(reason: str) -> dict:
    return {"status": "withheld", "reason": reason, "note": _ISSUES[reason]}


def _checked(ledgers: dict, pages: dict) -> tuple[dict, tuple[str, str]] | None:
    result = activity._review_months(ledgers)
    paired = months._paired(result, ledgers, pages, source="local", totals=False)
    if paired["status"] != "checked":
        return None
    # The accounting pass requires one scope and mark policy across the full range.
    opening = loads(next(iter(ledgers.values())).partition("\n")[0])
    return result, (opening["scope"], opening["mark_policy"])


def _measures(before: dict, after: dict) -> dict:
    if before.keys() != after.keys():
        raise ReviewError("ledger_input")
    return {
        name: {"before": value, "after": after[name]}
        for name, value in before.items()
        if name in _FIXED or value != after[name]
    }


def _compare(
    before: tuple[dict, dict], after: tuple[dict, dict], *, source: str, totals: bool
) -> dict:
    """Check both copies, including quiet months, before exposing either report."""
    old_ledger, old_pages = before
    new_ledger, new_pages = after
    if list(old_ledger) != list(new_ledger):
        return _withheld("input")
    first, second = _checked(old_ledger, old_pages), _checked(new_ledger, new_pages)
    if first is None or second is None:
        return _withheld("receipts")
    (old, policy), (new, revised) = first, second
    if policy != revised:
        return _withheld("scope")
    edits = {
        "ledgers": [k for k in old_ledger if old_ledger[k] != new_ledger[k]],
        "receipts": [k for k in old_ledger if old_pages[k] != new_pages[k]],
    }
    report = {
        "status": "changed" if any(edits.values()) else "unchanged",
        "source": source,
        "coverage_verified": False,
        "note": _NOTE,
    }
    if totals:
        report.update(
            inputs_changed=edits,
            months={
                key: _measures(values, new["months"][key]) for key, values in old["months"].items()
            },
            totals=_measures(old["totals"], new["totals"]),
        )
    return report


def _report(opts: argparse.Namespace) -> dict:
    if opts.demo:
        return _compare(
            (examples(), receipt_examples()),
            (examples(corrected=True), receipt_examples()),
            source="fictional",
            totals=True,
        )
    names = activity._month_names(opts.start, opts.end)
    with ExitStack() as stack:

        def read(pair):
            return tuple(stack.enter_context(activity._month_copies(Path(p), names)) for p in pair)

        before, after = read(opts.before), read(opts.after)
        if all(Path(a).samefile(b) for a, b in zip(opts.before, opts.after)):
            return _withheld("same")
        return _compare(before, after, source="local", totals=opts.local_totals)


def _text(report: dict) -> str:
    if report["status"] == "withheld":
        return f"Withheld ({report['reason']}). {report['note']}"
    lines = [f"{report['source'].capitalize()} records · {report['status']}", report["note"]]
    if report["source"] == "fictional":
        lines.append(
            "The January 2 mark rose from $0.80 to $0.90. A higher peak deepened the drawdown."
        )
    if "totals" in report:
        for kind, periods in report["inputs_changed"].items():
            lines.append(f"Changed {kind}  {', '.join(periods) or 'none'}")
        lines.append("Period   Measure                          Before          After")
        for label, measures in [*report["months"].items(), ("All", report["totals"])]:
            for name, pair in measures.items():
                mark = " *" if pair["before"] != pair["after"] else ""
                title = _FIXED.get(name, name.replace("_", " ").capitalize())
                lines.append(
                    f"{label:<8} {title:<25} {pair['before']:>13} {pair['after']:>14}{mark}"
                )
        lines.append("* Changed displayed figure. Drawdown uses observed checkpoints.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        report = _report(_options(args))
    except OptionsError:
        report = _withheld("options")
    except Exception:
        report = _withheld("input")
    print(json.dumps(report, sort_keys=True) if "--json" in args else _text(report))
    return {"unchanged": 0, "changed": 1, "withheld": 2}[report["status"]]


if __name__ == "__main__":
    sys.exit(main())
