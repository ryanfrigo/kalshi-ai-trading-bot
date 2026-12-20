"""Recheck saved outcomes against normalized settlements without changing either input."""

from collections import Counter

from kalshi_toolbox.agent.learnings import reconcile_outcomes, unassigned_settlements
from kalshi_toolbox.agent.policy_history import evidence_for, evidence_missing
from kalshi_toolbox.agent.settle import settlement_to_record


def disputed_outcomes(rows: list[dict], settlements: list[dict]) -> set[int]:
    """Return indices whose stored result cannot be reproduced from this evidence.

    Reconciliation normally preserves all prior outcomes. Remove those labels in
    memory so a stale result cannot verify itself. Check each share of a pooled
    settlement even if a pair of changes would leave the total unchanged.
    """
    unlabeled = [dict(row, outcome=None) for row in rows]
    rebuilt, _ = reconcile_outcomes(unlabeled, settlements)
    disputed = set()
    for i, (old, new) in enumerate(zip(rows, rebuilt, strict=True)):
        saved = old.get("outcome")
        if saved is None:
            continue
        expected = new.get("outcome")
        if (
            not isinstance(saved, dict)
            or not expected
            or saved.get("won") is not expected["won"]
            or type(saved.get("pnl")) not in (int, float)
            or saved["pnl"] != expected["pnl"]
            or saved.get("pnl_source") != expected["pnl_source"]
            or saved.get("settled_time") != expected["settled_time"]
        ):
            disputed.add(i)
    return disputed


def reviewed_predictions(rows: list[dict], settlements: list[dict]) -> list[dict]:
    """Withhold all labels for a disputed market without changing saved evidence."""
    if not any(row.get("outcome") is not None for row in rows):
        return rows
    disputed = {rows[i]["ticker"] for i in disputed_outcomes(rows, settlements)}
    if not disputed:
        return rows
    return [dict(row, outcome=None) if row["ticker"] in disputed else row for row in rows]


def _account_records(reviewed: list[dict], settlements: list[dict]) -> list[dict]:
    """Count each remaining account position once without attaching a forecast."""
    journaled = {row.get("ticker") for row in reviewed if row.get("outcome")}
    extra = []
    for settlement in settlements:
        row = settlement_to_record(settlement)
        if row and row.get("ticker") not in journaled:
            extra.append(row)
            journaled.add(row.get("ticker"))
    return reviewed + extra


def merge_settlement_records(reconciled: list[dict], settlements: list[dict]) -> list[dict]:
    """Keep a position's cash once even if a disputed prediction loses its label."""
    return _account_records(reviewed_predictions(reconciled, settlements), settlements)


def history_matches(rows: list[dict], settlements: list[dict], policy: dict) -> bool:
    """Validate payouts, earlier evidence and legacy coverage floors.

    Extra account settlements need no journal owner. Deduplicate them in the
    same way as the policy builder. No policy is rebuilt or applied here.
    """
    if disputed_outcomes(rows, settlements) or unassigned_settlements(rows, settlements):
        return False
    meta = policy.get("meta", {})
    if "evidence" in meta and evidence_missing(meta, evidence_for(rows, settlements)):
        return False
    settled = [row for row in rows if row.get("outcome")]
    if len(settled) < meta.get("journal_settled_n", 0):
        return False
    corpus = _account_records(rows, settlements)
    if sum(1 for row in corpus if row.get("outcome")) < meta.get("settled_n", 0):
        return False
    methods = Counter(row.get("method") for row in settled if row.get("method"))
    return all(
        methods[rule["label"]] >= rule.get("n", 1)
        for rule in policy.get("blocks", [])
        if rule["dimension"] == "method"
    )
