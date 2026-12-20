"""Run ``python -m kalshi_toolbox.agent.receipts --demo`` offline.

Two fills share an order and timestamp. Moving the fees between them preserves
every account total. The independent page check can still catch the mistake.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kalshi_toolbox.agent import activity, fill_audit
from kalshi_toolbox.agent.activity_example import DEMO
from kalshi_toolbox.utils.offline_args import Once, OptionsError, QuietParser

_NOTE = "Check provenance, completeness and ownership independently. No performance claim."
_GUIDE = (
    """Private input contract
  Keep two inactive UTF-8 JSONL copies outside Git, at most 8 MiB per file.
  LEDGER uses the equity activity format with original fill and order IDs.
  PAGES contains primary account receipts for that same UTC interval.
  Inspect --example pages for the exact envelope. Never include headers or keys.

  1. Record the same opaque scope on every line. Begin and end with the
     trades_created_ts cutoff checked before and after collection.
  2. Keep each page's query and response. Include subaccount 0 and both
     checkpoint times as min_ts and max_ts in whole Unix seconds. Use that
     entire range on each required source. Keep all markets and exchanges.
  3. Include historical pages when opening before the cutoff and portfolio
     pages when closing at or after it. Follow each cursor to an explicit
     empty string. Keep overlap. The check compares both copies by fill ID.
  4. Include subaccount_number, exchange_index, UTC created_time ending in Z,
     book_side, ticker, fill_id, order_id, count_fp, yes_price_dollars and
     fee_cost in every fill. Use exact strings for prices, quantities and fees.

Results cover only the supplied fills. Verify transfers, settlements and marks
separately. """
    + _NOTE
)
_HINTS = {
    "options": "Check --help and choose one input mode.",
    "input": "Use two stable, readable UTF-8 copies without links. Limit each file to 8 MiB.",
    "ledger": "Check the normalized ledger against independent cash and position records.",
    "pages": "Check JSONL records against --example pages and preserve original evidence.",
    "scope": "Keep one account alias on every ledger, cutoff and page record.",
    "cutoff": "Use equal before and after cutoffs. Preserve both copies if they differ.",
    "partition": "Check historical and current coverage, the cutoff and each exchange index.",
    "query": "Check the unfiltered primary scope, opening and closing timestamps and limit.",
    "cursor": "Follow every cursor in order through the explicit empty final cursor.",
    "window": "Check fill timestamps at or outside the checkpoint boundaries.",
    "execution": "Check original fill fields, aliases, exact amounts and primary scope.",
    "overlap": "Copies of one fill disagree across sources. Preserve both for review.",
    "duplicate": "An ID repeats within one source. Check page order and export stability.",
    "missing": "A ledger fill is absent from the saved pages. Check IDs and archive coverage.",
    "extra": "A saved fill is absent from the ledger. Include manual activity.",
    "empty": "An empty comparison cannot establish the absence of fills.",
    "identity": "Check order and request references and market on each fill.",
    "direction": "Compare book direction for each fill.",
    "quantity": "Check fractional quantities on individual fills, including partial orders.",
    "price": "Compare YES prices on individual fills, including asks.",
    "fee": "Compare each fill's charge. Equal total fees can hide a swap.",
    "time": "Compare each UTC timestamp including fractional seconds.",
}


def _pages() -> str:
    """Independent fictional receipts, including one fill seen in both sources."""

    def fill(i, order, ticker, book, quantity, price, fee, hour):
        return dict(
            fill_id=f"f{i}",
            order_id=f"o{order}",
            ticker=ticker,
            book_side=book,
            count_fp=quantity,
            yes_price_dollars=price,
            fee_cost=fee,
            created_time=f"2026-01-01T{hour:02d}:00:00Z",
            subaccount_number=0,
            exchange_index=0,
        )

    def page(source, fills, cursor="", next_cursor=""):
        query = dict(min_ts=1767225600, max_ts=1767355200, limit=2, subaccount=0)
        if cursor:
            query["cursor"] = cursor
        return dict(
            scope="fiction",
            source=source,
            query=query,
            response=dict(fills=fills, cursor=next_cursor),
        )

    first = fill(1, 1, "RED", "bid", "1.5", "0.4", "0.0100", 1)
    second = fill(2, 1, "RED", "bid", "0.5", "0.41", "0.0050", 1)
    shared = fill(3, 2, "BLUE", "ask", "1", "0.5", "0.01", 2)
    final = fill(4, 3, "RED", "ask", "0.50", "0.56", "0.01", 16)
    cutoff = dict(scope="fiction", source="cutoff", trades_created_ts="2026-01-01T02:00:00.001Z")
    rows = [
        cutoff,
        page("historical", [shared, second], next_cursor="next"),
        page("historical", [first], "next"),
        page("portfolio", [final, shared]),
        cutoff,
    ]
    return "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)


def _swap() -> str:
    rows = [json.loads(line) for line in DEMO.splitlines()]
    rows[1]["fee_cost"], rows[2]["fee_cost"] = rows[2]["fee_cost"], rows[1]["fee_cost"]
    return "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)


def _demo() -> dict:
    pages, changed = _pages(), _swap()
    original = fill_audit.compare(DEMO, pages)
    swapped = fill_audit.compare(changed, pages)
    equal = activity.review_jsonl(DEMO) == activity.review_jsonl(changed)
    if swapped.get("reason") != "fee" or not equal:
        return {
            "source": "fictional",
            "status": "withheld",
            "reason": "ledger",
            "coverage_verified": False,
        }
    return dict(original, source="fictional", swapped="fee", equal_totals=equal)


def _options(args):
    parser = QuietParser(
        prog="python -m kalshi_toolbox.agent.receipts",
        description="Compare each fill with a second source. Offline and read-only.",
        epilog=_GUIDE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Catch a fictional fee swap.")
    mode.add_argument(
        "--example",
        action=Once,
        choices=("ledger", "swapped", "pages"),
        help="Print fictional input as JSON Lines.",
    )
    mode.add_argument("--ledger", action=Once, help="Private activity copy. Requires --pages.")
    parser.add_argument("--pages", action=Once, help="Independent copy of the fill pages.")
    parser.add_argument("--json", action="store_true", help="Only fixed codes and labels.")
    opt = parser.parse_args(args)
    if (
        (opt.ledger is None) != (opt.pages is None)
        or (opt.example and opt.json)
        or (opt.ledger is not None and (not opt.ledger.strip() or not opt.pages.strip()))
    ):
        raise OptionsError
    return opt


def _text(report):
    if report["status"] == "withheld":
        reason = report["reason"]
        return f"Withheld ({reason}). {_HINTS[reason]}"
    if report["source"] == "fictional":
        return (
            "Fictional account · Four fills matched. One also appeared in the archive.\n"
            "Swap the first two fees. The balance and every total stay the same.\n"
            "The receipt check withholds the result because each charge belongs to a fill.\n"
            "Try --example ledger, --example swapped and --example pages.\n" + _NOTE
        )
    return "Matched the supplied fills to the saved pages. " + _NOTE


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        opt = _options(args)
        if opt.example:
            print(
                {"ledger": lambda: DEMO, "swapped": _swap, "pages": _pages}[opt.example](), end=""
            )
            return 0
        if opt.demo:
            report = _demo()
        else:
            report = dict(
                fill_audit.compare_files(Path(opt.ledger), Path(opt.pages)), source="local"
            )
    except OptionsError:
        report = {"status": "withheld", "coverage_verified": False, "reason": "options"}
    print(json.dumps(report, sort_keys=True) if "--json" in args else _text(report))
    return 0 if report["status"] == "matched" else 2


if __name__ == "__main__":
    raise SystemExit(main())
