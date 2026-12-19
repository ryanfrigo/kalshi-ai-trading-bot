"""Generate the portable first-run tour entirely from the public fictional examples."""

import json
from importlib.resources import files

from kalshi_toolbox.agent import activity, activity_example
from kalshi_toolbox.agent.activity_page import render_replay
from kalshi_toolbox.agent.investigation import fictional_case, render_investigation
from kalshi_toolbox.depth_review import render_lesson as render_book
from kalshi_toolbox.utils.balances import exact_amounts
from kalshi_toolbox.utils.depth import demo_book, review_depth
from kalshi_toolbox.utils.local_html import render_lesson, write_local_html


@exact_amounts()
def render_tour() -> str:
    """The only inputs are the three fixed lessons shipped with this package."""
    case = fictional_case()
    ledger = activity.review_jsonl(activity_example.DEMO)
    records = (json.loads(line) for line in activity_example.DEMO.splitlines())
    checks = [row for row in records if row["type"] == "checkpoint"]
    lesson = {
        "depth": review_depth(demo_book(), side="yes", contracts="10", limit="0.4300"),
        "markets": case["markets"],
        "account": case["account_cents"],
        "matched": case["after"]["linked"],
        "subtotal": case["after"]["linked_cents"],
        "cash": [p["cash"] for p in checks],
        "flows": [p["flow_after"]["amount"] for p in checks if p["flow_after"]],
        "net": ledger["net_pnl_usd"],
        "downloads": {
            "book-lab.html": render_book(),
            "investigation.html": render_investigation(),
            "account-replay.html": render_replay(),
        },
    }
    template = files("kalshi_toolbox.data").joinpath("tour.html").read_text(encoding="utf-8")
    return render_lesson(template, "__TOUR__", lesson)


def write_tour(destination: str) -> None:
    write_local_html(destination, render_tour())
