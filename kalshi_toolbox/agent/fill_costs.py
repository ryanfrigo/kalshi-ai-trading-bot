"""Compare the same hypothetical buy fills on one or several orders.

Run python -BS -m kalshi_toolbox.agent.fill_costs --demo for an example.
Use --help for the strict JSON input. No market access, account or order client.
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Context, Decimal, localcontext

from kalshi_toolbox.utils.balances import fixed_amount, fixed_count
from kalshi_toolbox.utils.fee_rounding import fee_ledgers, trade_fee, valid_buy_price
from kalshi_toolbox.utils.offline_args import OptionsError, QuietParser
from kalshi_toolbox.utils.strict_json import loads

_MAX_BYTES = 1_048_576
_FILL = {"contracts": "1.00", "price_usd": "0.40", "role": "taker", "multiplier": "1"}
_NOTE = (
    "Hypothetical buys. Prices, quantities and rates stay fixed. A new order starts "
    "without rounding credit. Check the actual series rates and executed fees separately."
)


def compare(plan: object) -> dict:
    """Compare a fresh order with one fresh order per fill, in supplied order.

    Assume new purchases of the same side and no other costs. A maker fill can
    follow a taker fill. A fee-exempt leg uses an explicit zero multiplier.
    No attempt is made to reconstruct matching, liquidity or actual executions.
    """
    if type(plan) is not dict or plan.keys() != {"fills"}:
        raise ValueError("Expected a list of fills")
    fills = plan["fills"]
    if type(fills) is not list or not 1 <= len(fills) <= 10_000:
        raise ValueError("Invalid number of fills")
    with localcontext(Context(prec=64)):
        ledgers = fee_ledgers()
        cost = units = Decimal(0)
        for row in fills:
            if type(row) is not dict or row.keys() != _FILL.keys():
                raise ValueError("Incomplete fill or unexpected field")
            count = fixed_count(row["contracts"])
            price = fixed_amount(row["price_usd"])
            factor = fixed_amount(row["multiplier"])
            if not count or not valid_buy_price(price):
                raise ValueError("Invalid quantity or price")
            if row["role"] not in ("maker", "taker"):
                raise ValueError("Unknown liquidity role")
            fee = trade_fee(count, price, factor, maker=row["role"] == "maker")
            principal = price * count
            for ledger in ledgers.values():
                ledger.add_buy(principal, fee)
            units += count
            cost += principal
        return {
            "schema": 1,
            "status": "estimated",
            "source": "scenario",
            "fills": len(fills),
            "contracts": f"{units:.2f}",
            "notional_dollars": f"{cost:.6f}",
            "precision": {name: ledger.comparison(cost, units) for name, ledger in ledgers.items()},
            "note": _NOTE,
        }


def _text(report: dict) -> str:
    if report["status"] != "estimated":
        return str(report["note"])
    heading = "Fictional example" if report["source"] == "fictional" else "Scenario"
    lines = [f"{heading} · {report['fills']} fills · {report['contracts']} contracts"]
    for key, name in (("direct", "Direct ($0.0001)"), ("non_direct", "Non-direct ($0.01)")):
        amounts = report["precision"][key]
        lines.append(f"\n{name} · separate orders add ${amounts['extra_cost_dollars']}")
        for kind, label in (("one_order", "One order"), ("separate_orders", "Separate orders")):
            row = amounts[kind]
            threshold = row["break_even_pct"] + "% to break even"
            if Decimal(row["win_dollars"]) < 0:
                threshold = "Costs exceed the full payout"
            lines.append(f"  {label:<17} ${row['fee_dollars']} in fees · {threshold}")
    return "\n".join([*lines, "", report["note"]])


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    parser = QuietParser(
        prog="python -m kalshi_toolbox.agent.fill_costs",
        description="Estimate rounding on hypothetical buys offline. Keep inputs and reports local.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
        epilog=(
            "One order versus one order per fill. Supply 1 to 10,000 buys in time order.\n"
            "Example JSON for --stdin (UTF-8, at most 1 MiB)\n"
            + json.dumps({"fills": [_FILL, dict(_FILL, role="maker", multiplier="0")]}, indent=2)
            + "\nAll fields are required strings. Use positive contracts (2 decimals at most),\n"
            "a price in dollars strictly between 0 and 1 (4 decimals at most), role taker\n"
            "or maker, and a nonnegative multiplier (6 decimals at most). For example,\n"
            "taker × 1 uses 7%, maker × 1 uses 1.75% and maker × 0 has no model fee.\n"
            "A rebate cannot make the fee negative. Unused rounding is not a cash balance.\n"
            "https://docs.kalshi.com/getting_started/fee_rounding\n"
            "https://kalshi.com/docs/kalshi-fee-schedule.pdf\n"
            "Exit 0 for a complete estimate, 2 when withheld."
        ),
    )
    how = parser.add_mutually_exclusive_group(required=True)
    how.add_argument("--demo", action="store_true", help="Use ten invented fills at 40 cents.")
    how.add_argument("--stdin", action="store_true", help="Read a single JSON object.")
    parser.add_argument(
        "--json", action="store_true", help="Include full precision and break-even."
    )
    try:
        options = parser.parse_args(args)
        if options.demo:
            report = dict(compare({"fills": [_FILL] * 10}), source="fictional")
        else:
            stream = getattr(sys.stdin, "buffer", None)
            if stream is None:
                raise ValueError
            raw = stream.read(_MAX_BYTES + 1)
            if not isinstance(raw, bytes) or len(raw) > _MAX_BYTES:
                raise ValueError
            report = compare(loads(raw.decode("utf-8")))
    except (OptionsError, ValueError, RecursionError, OSError, ArithmeticError):
        report = {
            "status": "withheld",
            "note": "Estimate withheld. Check the fill fields and units with --help.",
        }
    print(json.dumps(report, sort_keys=True) if "--json" in args else _text(report))
    return 0 if report["status"] == "estimated" else 2


if __name__ == "__main__":
    raise SystemExit(main())
