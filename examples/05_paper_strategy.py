"""Test one probability against one quote. Paper only, no account or AI needed.

    python3 -SB -m examples.05_paper_strategy --demo
    python3 -SB -m examples.05_paper_strategy --demo --prob .44
    python3 -SB -m examples.05_paper_strategy TICKER --prob .45 --count 10

The last command reads a public market. Add --freeze PATH to keep a private
receipt for later scoring. Nothing is written by default.
"""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re

from kalshi_toolbox.paper import capture
from kalshi_toolbox.paper.books import BOOK_ISSUES, Top
from kalshi_toolbox.paper.forecasts import Forecast
from kalshi_toolbox.paper.forward import freeze
from kalshi_toolbox.paper.study import Snapshot, evaluate
from kalshi_toolbox.workbench import Rule, fee


def hundredths(text: str) -> int:
    """Convert .45 to 45 without rounding an input across a threshold."""
    if not re.fullmatch(r"(?:[01](?:\.[0-9]{0,2}0*)?|\.[0-9]{1,2}0*)", text):
        raise argparse.ArgumentTypeError("use hundredths, e.g. 0.45")
    whole, _, fraction = text.partition(".")
    return int(whole or 0) * 100 + int((fraction + "00")[:2])


def explain(snapshot, forecast, rule):
    row = evaluate([snapshot], [forecast], rule=rule).rows[0]
    if snapshot.book is None:
        print("Skip ·", BOOK_ISSUES[row["book_issue"]])
        return
    q = snapshot.book.quote
    print(f"YES {q.yes_ask}¢ × {q.yes_depth}   NO {q.no_ask}¢ × {q.no_depth}   P(YES) {forecast.yes_pct}%")
    side, price = row["side"], row["price_cents"]
    if row["reason"] == "limit":
        print(f"Skip · {side.upper()} costs {price}¢ above the {rule.limit}¢ limit")
        return
    if row["reason"] not in ("filled", "partial", "edge"):
        print("Skip ·", "no whole contract available" if row["reason"] == "empty" else row["reason"])
        return

    yes = side == "yes"
    # For a skip, show the comparison that would have applied at visible depth.
    size = row["filled"] or min(rule.size, q.yes_depth if yes else q.no_depth)
    charge = row["fee_cents"] if row["filled"] else fee(size, price)
    debit = size * price + charge
    expected = size * (forecast.yes_pct if yes else 100 - forecast.yes_pct) - debit
    print(f"After estimated fee · expected {expected:+}¢ · required {size * rule.min_edge}¢")
    if not row["filled"]:
        print(f"Skip · {side.upper()} falls short after the {charge}¢ fee estimate")
        return
    print(f"Paper {side.upper()} · {size} of {rule.size} at {price}¢ · fee {charge}¢ · debit {debit}¢")
    win, loss = size * 100 - debit, -debit
    print(f"If YES {win if yes else loss:+}¢ · if NO {loss if yes else win:+}¢")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("ticker", nargs="?", help="active public binary market")
    parser.add_argument("--demo", action="store_true", help="offline, fictional quote")
    parser.add_argument("--prob", type=hundredths, help="P(YES) from 0 to 1 in steps of .01")
    parser.add_argument("--min-edge", type=hundredths, default=3, help="$.01 to $.20 per contract, default $.03")
    parser.add_argument("--max-price", type=int, default=99, help="limit in cents, 1 to 99")
    parser.add_argument("--count", type=int, default=10, help="requested contracts, 1 to 20")
    parser.add_argument("--freeze", type=Path, help="record to a new file before close, public quotes only")
    args = parser.parse_args(argv)
    if args.demo and (args.ticker is not None or args.freeze):
        parser.error("use --demo without a ticker or receipt")
    if not args.demo and (not args.ticker or args.prob is None):
        parser.error("choose --demo or supply a ticker and --prob")
    if args.freeze and (args.freeze.exists() or args.freeze.is_symlink()):
        parser.error("choose a new receipt file")

    try:
        rule = Rule("forecast", size=args.count, limit=args.max_price, min_edge=args.min_edge)
        # Fix the probability before reading the book. No result is used here.
        now = datetime.now(timezone.utc)
        estimate = Forecast(args.ticker or "SIM", now, 45 if args.prob is None else args.prob)
        if args.demo:
            book = Snapshot("SIM", "EXAMPLE", now, now + timedelta(hours=1), Top(4000, 6200, 300, 700))
        else:
            book = capture.read_snapshot(estimate.ticker)
        if args.freeze:
            saved = freeze(args.freeze, [book], [estimate], rule=rule)
    except ValueError as exc:
        parser.error(str(exc))

    print("Fictional book" if args.demo else "Public book", "· paper only · no order")
    explain(book, estimate, rule)
    if args.freeze:
        print("Receipt SHA-256", saved["sha256"])


if __name__ == "__main__":
    main()
