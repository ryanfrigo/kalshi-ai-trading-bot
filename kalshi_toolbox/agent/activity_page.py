"""Build the interactive cash and inventory lesson from the reviewed fictional ledger."""

import json
from decimal import Decimal
from importlib.resources import files

from kalshi_toolbox.agent import activity, activity_example
from kalshi_toolbox.agent.equity import ReviewError
from kalshi_toolbox.utils.balances import exact_amounts
from kalshi_toolbox.utils.local_html import render_lesson


def _mismatch(example: str, expected: str) -> int:
    try:
        activity.review_jsonl(example)
    except ReviewError as error:
        if error.code == expected and error.row == 5:
            return error.row
    raise ValueError("The fictional mismatch no longer produces the expected finding")


@exact_amounts()
def fictional_replay() -> dict:
    """Take no input paths. Run the same verifier behind all three example states."""
    demo = activity_example.DEMO
    metrics = activity.review_jsonl(demo)
    errors = {
        "inventory": _mismatch(demo.replace('"BLUE":', '"GREEN":', 1), "inventory"),
        "cash": _mismatch(demo.replace('"fee_cost":"0.01"', '"fee_cost":"0.02"', 1), "cash"),
    }
    points = []
    transfers = Decimal(0)
    for n, line in enumerate(demo.splitlines(), 1):
        record = json.loads(line)
        if record["type"] != "checkpoint":
            continue
        marks = sum(
            (
                abs(Decimal(p["position_fp"])) * Decimal(p["mark_dollars"])
                for p in record["positions"].values()
            ),
            Decimal(0),
        )
        value = Decimal(record["cash"]) + marks
        points.append(
            {
                "row": n,
                "marks": str(marks),
                "equity": str(value),
                "transfers": str(transfers),
                "adjusted": str(value - transfers),
            }
        )
        # Each external transfer happens just after the statement it accompanies.
        if record["flow_after"]:
            transfers += Decimal(record["flow_after"]["amount"])

    change = Decimal(points[-1]["adjusted"]) - Decimal(points[0]["adjusted"])
    if len(points) != 4 or change != Decimal(metrics["net_pnl_usd"]):
        raise ValueError("Inconsistent fictional account change")
    return {"example": demo, "points": points, "metrics": metrics, "errors": errors}


def render_replay() -> str:
    lesson = fictional_replay()
    template = files("kalshi_toolbox.agent").joinpath("activity.html").read_text(encoding="utf-8")
    return render_lesson(template, "__LESSON__", lesson)
