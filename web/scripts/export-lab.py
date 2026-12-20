"""Write only the fixed examples from a reviewed install of the offline Python lab."""

import asyncio
import json
import sys

from kalshi_toolbox.lab_server import run_exercise


CASES = {
    "book_demo": [{"side": "yes", "contracts": 10, "limit_cents": limit} for limit in (40, 43, 45)],
    "ownership_demo": [
        {"receipt": "missing", "extra_cents": 0},
        {"receipt": "matched", "extra_cents": 0},
        {"receipt": "matched", "extra_cents": 2},
    ],
    "statement_demo": [
        {"mismatch": name} for name in ("none", "cash", "inventory", "swapped_fees", "missing_page")
    ],
    "payoff_demo": [{"price_cents": 40, "contracts": 10, "extra_cents": cost} for cost in (0, 1, 5)],
}


async def examples():
    output = {}
    for name, scenarios in CASES.items():
        output[name] = []
        for args in scenarios:
            response = await run_exercise(name, args)
            if response.get("fictional") is not True:
                raise ValueError("Expected a fictional exercise")
            output[name].append({
                "request": {"name": name, "arguments": args},
                "response": response,
            })
    return output


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("This script takes no inputs.")
    print(json.dumps(asyncio.run(examples()), indent=2, allow_nan=False))
