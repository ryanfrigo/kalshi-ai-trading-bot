"""Recreate the public policy fixtures in memory in both source and wheel installs."""

from kalshi_toolbox.agent.policy import apply_policy


def sample_records() -> tuple[list[dict], list[dict]]:
    """Six forecasts for calibration plus twenty settlements without forecasts."""
    journal = [
        {
            "ts": f"2026-05-02T{i:02}:00:00Z", "strategy": "claude",
            "ticker": f"KXDEMOHC-26-{i}", "side": "yes", "action": "buy",
            "count": 10, "price": 0.5, "est_prob": 0.92, "edge": 0.42,
            "rationale": "demo overconfident band", "category": "KXDEMOHC",
            "order_id": f"o{i}", "outcome": {"won": i < 3, "pnl": 5.0 if i < 3 else -5.0},
        }
        for i in range(6)
    ]
    settlements = []
    for event, n, side, count, cost in (
        ("KXCPI-26MAY", 6, "yes", 10, 3.0),
        ("KXMARCHMAD-26", 6, "yes", 8, 2.0),
        ("KXALIENS-27", 8, "no", 20, 18.4),
    ):
        won = side == "no"
        revenue = float(count) if won else 0.0
        for i in range(n):
            settlements.append({
                "ticker": f"{event}-{i}", "event": event, "held_side": side, "count": count,
                "won": won, "result": "no", "cost": cost, "revenue": revenue,
                "fee": 0.0, "pnl": round(revenue - cost, 2), "settled_time": "2026-05-01T00:00:00Z",
            })
    return journal, settlements


def example_decisions(policy: dict) -> list[dict]:
    """Hold the side fixed. Change the category and then the estimate."""
    decisions = [
        {"side": "yes", "category": "KXCPI", "est_prob": 0.92},
        {"side": "yes", "category": "KXDEMOHC", "est_prob": 0.92},
        {"side": "yes", "category": "KXDEMOHC", "est_prob": 0.65},
    ]
    return [{**decision, **apply_policy(policy, decision)} for decision in decisions]
