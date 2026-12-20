"""Settlement cash summaries for an already reconciled, time-ordered journal sample."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from fractions import Fraction

from kalshi_toolbox.utils.balances import exact_amounts, fixed_count
from kalshi_toolbox.utils.order_evidence import identifier


def _net(row: dict) -> Decimal:
    # Reconciliation assigns settlement cash including fees to each order.
    return Decimal(str(row["outcome"]["pnl"]))


@exact_amounts()
def net_per_contract(rows: list[dict]) -> float:
    """Divide once, after summing dollars and units. Only the display ratio is a float."""
    net = sum(_net(row) for row in rows)
    count = sum(fixed_count(str(row["count"])) for row in rows)
    return float(Fraction(net) / Fraction(count))


@exact_amounts()
def sample_cash(rows: list[dict], settlements: list[dict]) -> dict | None:
    """Group related markets by supplied event ID. Never return individual IDs.

    https://docs.kalshi.com/api-reference/portfolio/get-settlements
    An unknown event prevents the concentration check. Counts of distinct
    events do not establish that the underlying forecasts are independent.
    """
    if not rows:
        return None
    events = {s["ticker"]: s.get("event") for s in settlements}
    totals = defaultdict(Decimal)
    known = True
    for row in rows:
        try:
            event = identifier(events[row["ticker"]])
        except (KeyError, ValueError):
            known = False
        else:
            totals[event] += _net(row)
    # Withhold the event stress if alternate spellings could inflate coverage.
    if len({event.upper() for event in totals}) != len(totals):
        known = False
    net = sum(_net(row) for row in rows)
    return {
        "units": format(sum(fixed_count(str(row["count"])) for row in rows), ".2f"),
        "net_dollars": format(net, ".6f"),
        "events": len(totals) if known else None,
        "net_without_best_event": format(net - max(totals.values()), ".6f") if known else None,
    }
