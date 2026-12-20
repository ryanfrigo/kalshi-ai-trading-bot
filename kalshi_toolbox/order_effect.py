"""Explain how one hypothetical fill changes a signed binary position.

Run ``python -m kalshi_toolbox.order_effect --filled 6`` to stop at flat.
Add ``--as-sell`` to see the equivalent wording or ``--json`` for an agent.
The command uses fictional cases and has no exchange, settings or file inputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal

from kalshi_toolbox.utils.balances import exact_amounts, fixed_count, signed_count
from kalshi_toolbox.utils.order_evidence import requested_direction


def _quantity(value: Decimal) -> str:
    return format(value, ".2f") if value else "0.00"


def explain_fill(
    *, position: str, side: str, action: str, requested: str, filled: str, price_cents: int
) -> dict:
    """Split a hypothetical fill into contracts closed and opened in one market.

    Positive inventory means YES and negative means NO. Counts are decimal
    strings in hundredths. Price is in whole cents on the named side.
    max_close assumes no other orders. This calculation cannot establish
    ownership, simulate matching, price a settlement or authorize an order.
    """
    if type(price_cents) is not int or not 1 <= price_cents <= 99:
        raise ValueError("Expected a whole-cent price from 1 through 99")
    outcome = requested_direction({"side": side, "action": action})
    before = signed_count(position)
    size = fixed_count(requested)
    executed = fixed_count(filled)
    if not size or executed > size:
        raise ValueError("Use a positive request and a fill within that request")

    with exact_amounts():
        change = executed if outcome == "yes" else -executed
        opposes = (before > 0 and outcome == "no") or (before < 0 and outcome == "yes")
        max_close = min(abs(before), size) if opposes else Decimal(0)
        closed = min(max_close, executed)
        after = before + change
        if not executed:
            effect = "unfilled"
        elif not before:
            effect = "opened"
        elif not opposes:
            effect = "added"
        elif not after:
            effect = "closed"
        elif executed > closed:
            effect = "flipped"
        else:
            effect = "reduced"

        return {
            "action": action,
            "side": side,
            "price_cents": price_cents,
            "requested": _quantity(size),
            "filled": _quantity(executed),
            "position_before": _quantity(before),
            "position_after": _quantity(after),
            "closed": _quantity(closed),
            "opened": _quantity(executed - closed),
            "effect": effect,
            "opposes_position": opposes,
            "max_close": _quantity(max_close),
            "book_side": "bid" if outcome == "yes" else "ask",
            "yes_price_cents": price_cents if side == "yes" else 100 - price_cents,
            "equivalent": {
                "action": "sell" if action == "buy" else "buy",
                "side": "no" if side == "yes" else "yes",
                "price_cents": 100 - price_cents,
            },
        }


# Opening position, buy side, requested, example fill and side price.
_CASES = {
    "flip": ("6", "no", "9", "8", 37),
    "trim": ("-7.50", "yes", "4", "3.50", 42),
    "add": ("3", "yes", "5", "4", 52),
    "open": ("0", "no", "5", "2.50", 41),
}


def demo(case: str = "flip", *, filled: str | None = None, as_sell: bool = False) -> dict:
    """Replay a fixed exercise. A sell swaps the side and complements the price."""
    if type(case) is not str or case not in _CASES or type(as_sell) is not bool:
        raise ValueError("Unknown example")
    position, side, requested, sample, cents = _CASES[case]
    if as_sell:
        side = "yes" if side == "no" else "no"
        cents = 100 - cents
    review = explain_fill(
        position=position,
        side=side,
        action="sell" if as_sell else "buy",
        requested=requested,
        filled=sample if filled is None else filled,
        price_cents=cents,
    )
    return {"source": "fictional", "case": case, **review}


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(
            2, "Choose a listed case and a fill within its size, with up to two decimal places.\n"
        )


def _holding(value: str) -> str:
    if value == "0.00":
        return "flat"
    return value[1:] + " NO" if value.startswith("-") else value + " YES"


def main() -> None:
    parser = _Parser(
        description="Follow a fictional fill from one position to another. No account or network.",
        allow_abbrev=False,
    )
    parser.add_argument("--case", choices=_CASES, default="flip", help="Default is flip.")
    parser.add_argument(
        "--filled", help="Contracts filled up to the request. Try 0, 6 or 8 for flip."
    )
    parser.add_argument(
        "--as-sell", action="store_true", help="Express the same direction as a sale."
    )
    parser.add_argument("--json", action="store_true", help="Return machine-readable fields.")
    args = parser.parse_args()
    try:
        result = demo(args.case, filled=args.filled, as_sell=args.as_sell)
    except ValueError:
        parser.error("Invalid fill")
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"Fictional fill  /  {result['effect'].upper()}")
    print(
        " = ".join(
            f"{row['action'].title()} {row['side'].upper()} at {row['price_cents']} cents"
            for row in (result, result["equivalent"])
        )
    )
    print(
        f"Same book direction  ·  {result['book_side'].upper()} YES at {result['yes_price_cents']} cents"
    )
    print(
        f"{result['filled']} of {result['requested']} filled  ·  {result['closed']} closed  ·  {result['opened']} opened"
    )
    print(f"{_holding(result['position_before'])} -> {_holding(result['position_after'])}")
    print("One market, no other orders. Ownership, fees and profit are outside this example.")


if __name__ == "__main__":
    main()
