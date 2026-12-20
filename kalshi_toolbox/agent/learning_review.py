"""One bounded settlement review for CLI and MCP candidate learnings."""

from kalshi_toolbox.agent import journal, learnings
from kalshi_toolbox.agent.outcome_review import disputed_outcomes
from kalshi_toolbox.agent.settle import settlement_pnl
from kalshi_toolbox.risk.risk_governor import runtime_file
from kalshi_toolbox.utils.records import RecordError, same_records, writer_lock


def _append_if_current(expected: list[dict], candidates: list[dict]) -> list[dict]:
    if not candidates:
        return learnings.append_learnings([])
    # Always lock journal before learnings. A concurrent journal edit after
    # scoring must not leave recommendations based on a superseded snapshot.
    with writer_lock(runtime_file(journal.DEFAULT_JOURNAL_PATH)):
        if not same_records(expected, journal.load_journal(strict=True)):
            raise RecordError("Journal changed during review. Check a stable copy.")
        return learnings.append_learnings(candidates)


def review_learnings(raw: list[dict], today: str, *, dry: bool) -> dict:
    """Withhold the batch when any saved result cannot be verified.

    A missing settlement can be older than the bounded read. Treat it as
    incomplete coverage, never as a correction, a loss or a new result.
    """
    if type(dry) is not bool:
        raise ValueError("dry must be a boolean")
    settlements = [s for row in raw if (s := settlement_pnl(row)) is not None]
    original = journal.load_journal(strict=True)
    rows, newly = learnings.reconcile_outcomes(original, settlements)
    disputed = disputed_outcomes(rows, settlements)
    missing = learnings.unassigned_settlements(rows, settlements)
    report = {
        "date": today,
        "dry": dry,
        "journal_total": len(rows),
        "unverified_outcomes": len(disputed),
        "unassigned_settlements": missing,
        "review_required": bool(disputed or missing),
    }
    if report["review_required"]:
        return {
            **report,
            "reason": (
                "Learnings withheld. Check unassigned buys and saved outcomes against "
                "settlement receipts. Older outcomes may fall outside the recent history. "
                "No files were written."
            ),
            "reconciled": 0,
            "settled_total": None,
            "calibration": [],
            "edges": {},
            "candidates": [],
            "new_learnings": [],
        }

    # Validate both stores and compute the preview before the first write.
    previous = learnings.load_learnings(strict=True)
    calibration = learnings.calibration_table(rows)
    edges = learnings.edge_breakdown(rows)
    candidates = learnings.flag_rules(calibration, edges, today)
    additions = learnings.pending_learnings(candidates, previous)
    if not dry:
        if newly:
            journal.write_journal(rows, expected=original)
        # The files are individually durable, not a cross-file transaction.
        # Re-check the journal and deduplicate under the corresponding locks.
        additions = _append_if_current(rows if newly else original, candidates)
    return {
        **report,
        "reconciled": newly,
        "settled_total": sum(1 for row in rows if row.get("outcome")),
        "calibration": calibration,
        "edges": edges,
        "candidates": candidates,
        "new_learnings": additions,
    }
