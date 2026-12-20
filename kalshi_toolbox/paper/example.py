"""A fixed fictional paper ledger. No files, services, credentials or model calls."""

from datetime import datetime, timedelta, timezone

from kalshi_toolbox.paper.tracker import _with_estimate

AS_OF = datetime(2026, 6, 12, 18, 0, tzinfo=timezone.utc)


def signals() -> list[dict]:
    """Contrasting entries include a gross push, a refund and a scalar payout."""
    cases = [
        ("Will the West Pier ferry leave by noon?", "YES", 0.68, 0.72, "win", 1, 0.32),
        ("Will the clock tower ring at six?", "NO", 0.54, 0.64, "loss", 1, -0.54),
        ("Will the library open before the museum?", "YES", 0.37, 0.51, "win", 1, 0.63),
        ("Will the lantern festival start early?", "NO", 0.62, 0.67, "win", 0, 0.38),
        ("Will a blue boat cross the finish first?", "YES", 0.77, 0.82, "loss", 0, -0.77),
        ("What share of the trail will be open?", "YES", 0.55, None, "win", 0.59, 0.04),
        ("What share of the seats will be full?", "YES", 0.43, None, "push", 0.43, 0),
        ("Will the garden concert finish by nine?", "NO", 0.66, 0.72, "void", None, 0),
        ("Will the lighthouse open on Friday?", "NO", 0.41, 0.58, "pending", None, None),
        ("Will the night train arrive on time?", "YES", 0.68, 0.73, "pending", None, None),
    ]
    notes = {
        "void": "A refund returns the entry amount. The example charges no fee.",
        "push": "The payout covers the entry price. The estimated fee still counts.",
        "pending": "No final payout yet. Check the two possible endpoints above.",
    }
    rows = []
    for i, (title, side, price, confidence, outcome, payout, pnl) in enumerate(cases, 1):
        opened = AS_OF - timedelta(days=len(cases) - i, hours=6)
        settled = None if outcome == "pending" else (opened + timedelta(hours=4)).isoformat()
        note = notes.get(
            outcome, "Compare the payout on the selected side with the entry price and fee."
        )
        rows.append(
            _with_estimate(
                dict(
                    id=i,
                    timestamp=opened.isoformat(),
                    market_id=f"DEMO-{i:02}",
                    market_title=title,
                    side=side,
                    entry_price=price,
                    confidence=confidence,
                    reasoning=note,
                    strategy="Fictional",
                    outcome=outcome,
                    settlement_price=payout,
                    pnl=pnl,
                    settled_at=settled,
                )
            )
        )
    return rows
