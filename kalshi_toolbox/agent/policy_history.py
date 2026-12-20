"""Detect missing inputs to a private, locally derived decision policy.

These fingerprints detect accidental changes. They are neither proof of
account ownership nor protection from a writer able to edit the gate itself.
"""
import hashlib
import json
import re
from collections import Counter

from kalshi_toolbox.utils.records import RecordError


def _fingerprint(row: dict) -> str:
    try:
        raw = json.dumps(row, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    except (ValueError, RecursionError, TypeError):
        raise RecordError("Cannot verify the policy evidence") from None
    return hashlib.sha256(raw).hexdigest()


def evidence_for(reconciled: list[dict], settlements: list[dict]) -> dict:
    """Only settled decisions contribute. Keep duplicates and allow reordering."""
    decisions = []
    for row in reconciled:
        if not row.get("outcome"):
            continue
        # Exclude free-form notes. A change to an order, method, forecast,
        # realized result or any other decision field merits inspection.
        saved = {key: value for key, value in row.items() if key != "rationale"}
        decisions.append(_fingerprint(saved))
    return {
        "version": 1,
        "decisions": sorted(decisions),
        "settlements": sorted(_fingerprint(row) for row in settlements),
    }


def evidence_valid(meta: object) -> bool:
    """An absent legacy count differs from a damaged history floor."""
    if not isinstance(meta, dict):
        return False
    total = meta.get("settled_n")
    if "settled_n" in meta and (type(total) is not int or total < 0):
        return False
    if "journal_settled_n" in meta:
        linked = meta["journal_settled_n"]
        if type(linked) is not int or total is None or not 0 <= linked <= total:
            return False
    if "evidence" not in meta:
        return True  # Older files may only have counts.
    evidence = meta["evidence"]
    if not isinstance(evidence, dict) or set(evidence) != {"version", "settlements", "decisions"}:
        return False
    if type(evidence["version"]) is not int or evidence["version"] != 1:
        return False
    for key in ("decisions", "settlements"):
        tokens = evidence[key]
        if not isinstance(tokens, list) or not all(
            isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in tokens
        ):
            return False
    n = len(evidence["decisions"])
    expected = meta.get("journal_settled_n", n)
    return (
        type(expected) is int
        and n == expected
        and type(total) is int
        and n <= total <= n + len(evidence["settlements"])
    )


def evidence_missing(old_meta: object, current: dict) -> bool:
    if not isinstance(old_meta, dict) or "evidence" not in old_meta:
        return False
    if not evidence_valid(old_meta):
        raise RecordError("Saved gate evidence is invalid")
    prior = old_meta["evidence"]
    return any(Counter(prior[key]) - Counter(current[key]) for key in ("decisions", "settlements"))


def without_evidence(policy: dict) -> dict:
    """Keep private record fingerprints out of CLI output."""
    meta = policy.get("meta")
    if isinstance(meta, dict) and "evidence" in meta:
        return dict(policy, meta={k: v for k, v in meta.items() if k != "evidence"})
    return policy


def matches_derivation(saved: dict, derived: dict) -> bool:
    """Compare the rule sets and their shared metadata, including date and size."""
    comparable = without_evidence(saved)
    meta = comparable.get("meta")
    if isinstance(meta, dict):
        comparable = dict(
            comparable, meta={k: v for k, v in meta.items() if k != "journal_settled_n"}
        )
    return comparable == derived
