"""A fictional account close. No user inputs, configuration or account client."""

import base64
import hashlib
import json
from decimal import Decimal
from importlib.resources import files

from kalshi_toolbox.agent.attribution import review_sources
from kalshi_toolbox.agent.edge import edge_report
from kalshi_toolbox.agent.journal import make_decision_record, mark_outcome_unknown
from kalshi_toolbox.agent.learnings import reconcile_outcomes
from kalshi_toolbox.agent.pending import apply_receipt
from kalshi_toolbox.agent.settle import settlement_pnl
from kalshi_toolbox.utils.local_html import write_local_html


def _cents(amount: float) -> int:
    """This fixture uses only whole cents."""
    cents = Decimal(str(amount)) * 100
    if cents != int(cents):
        raise ValueError("fractional cents in walkthrough")
    return int(cents)


def _settled(ticker, side, count, cost, fee, result):
    return settlement_pnl(
        {
            "ticker": ticker,
            "event_ticker": f"EXAMPLE-{ticker}",
            "market_result": result,
            "yes_count_fp": str(count if side == "yes" else 0),
            "no_count_fp": str(count if side == "no" else 0),
            "yes_total_cost_dollars": cost if side == "yes" else "0.00",
            "no_total_cost_dollars": cost if side == "no" else "0.00",
            "fee_cost": fee,
            "revenue_dollars": str(count if result == side else 0),
            "settled_time": "2026-05-08T20:00:00Z",
        }
    )


def _decision(ticker, side, count, price, order_id):
    return make_decision_record(
        ticker,
        side,
        count,
        price,
        order_id=order_id,
        submission_route="cli",
        strategy="fictional",
        ts="2026-05-07T12:00:00Z",
    )


def _snapshot(journal, fills, manual, settlements):
    sources = review_sources(fills, journal, manual, totals=True)
    records, _ = reconcile_outcomes(journal, settlements)
    assessment = edge_report(records, "2026-05-08", settlements=settlements)
    matched = [r for r in records if r.get("outcome")]
    linked = sum(_cents(r["outcome"]["pnl"]) for r in matched)
    excluded = sum(_cents(s["pnl"]) for s in settlements) - linked
    return {
        "sources": sources,
        "linked": [r["ticker"] for r in matched],
        "linked_cents": linked,
        "linked_units": sum(r["count"] for r in matched),
        "excluded_cents": excluded,
        "verdict": assessment["verdict"],
        "unassigned_settlements": assessment["unassigned_settlements"],
    }


def fictional_case() -> dict:
    """Recompute both views with the same evidence checks as a private review.

    The single missing order is unique by construction. A real resolution also
    needs the full current and archive lookup in resolve_pending.
    """
    settlements = [
        _settled("FERRY", "yes", 20, "7.00", "0.32", "yes"),
        _settled("TRAIN", "yes", 6, "3.72", "0.10", "no"),
        _settled("BEACON", "no", 5, "3.50", "0.08", "no"),
    ]
    ferry = _decision("FERRY", "yes", 4, 0.35, "F-17")
    manual = [{"order_id": "F-23"}]
    train = mark_outcome_unknown(_decision("TRAIN", "yes", 10, 0.62, None), "REQ-42")
    beacon = _decision("BEACON", "no", 5, 0.70, "B-09")
    receipt = {
        "order_id": "T-42",
        "client_order_id": "REQ-42",
        "ticker": "TRAIN",
        "status": "canceled",
        "outcome_side": "yes",
        "book_side": "bid",
        "yes_price_dollars": "0.6200",
        "taker_fill_cost_dollars": "3.7200",
        "maker_fill_cost_dollars": "0.0000",
        "initial_count_fp": "10.00",
        "remaining_count_fp": "0.00",
        "fill_count_fp": "6.00",
    }
    recovered, change = apply_receipt(train, receipt)
    if not change or recovered.get("voided"):
        raise ValueError("unverified fictional receipt")
    lots = [4, 2]
    fills = [
        {
            "fill_id": f"EX-{i}",
            "order_id": oid,
            "ticker": ticker,
            "outcome_side": side,
            "count_fp": f"{units}.00",
        }
        for i, (ticker, oid, side, units) in enumerate(
            [
                ("FERRY", ferry["order_id"], "yes", ferry["count"]),
                ("FERRY", manual[0]["order_id"], "yes", 16),
                *(("TRAIN", receipt["order_id"], "yes", lot) for lot in lots),
                ("BEACON", beacon["order_id"], "no", beacon["count"]),
            ]
        )
    ]
    return {
        "before": _snapshot([ferry, train, beacon], fills, manual, settlements),
        "after": _snapshot([ferry, recovered, beacon], fills, manual, settlements),
        "recovery": {
            "request": train["client_order_id"],
            "order": receipt["order_id"],
            "requested": train["count"],
            "filled": recovered["count"],
            "lots": lots,
        },
        "shared": {
            "journal": ferry["order_id"],
            "manual": manual[0]["order_id"],
            "journal_units": ferry["count"],
            "manual_units": int(Decimal(fills[1]["count_fp"])),
        },
        "account_cents": sum(_cents(s["pnl"]) for s in settlements),
        "fees_cents": sum(_cents(s["fee"]) for s in settlements),
        "markets": [
            {
                "id": s["ticker"],
                "units": s["count"],
                "side": s["held_side"],
                "result": s["result"],
                "net_cents": _cents(s["pnl"]),
                "revenue_cents": _cents(s["revenue"]),
                "cost_cents": _cents(s["cost"]),
                "fee_cents": _cents(s["fee"]),
            }
            for s in settlements
        ],
    }


def _render(case: dict) -> str:
    """Format the internal fictional case for offline use."""
    html = files("kalshi_toolbox.sim").joinpath("investigation.html").read_text(encoding="utf-8")
    data = json.dumps(case, sort_keys=True, allow_nan=False, separators=(",", ":"))
    html = html.replace("__CASE__", data.replace("<", "\\u003c"))
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    fingerprint = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return html.replace("__SCRIPT_HASH__", fingerprint)


def render_investigation() -> str:
    """Render the fixed example only. No paths or external data enter the document."""
    return _render(fictional_case())


def write_investigation(destination: str) -> dict:
    """Return the same opening evidence the reader sees on the first screen."""
    case = fictional_case()
    write_local_html(destination, _render(case))
    return dict(case["before"]["sources"], investigation_written=True)
