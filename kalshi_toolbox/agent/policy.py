"""Edge Policy — closes the self-improvement loop.

The measurement half of the toolkit (``journal -> settle -> learnings -> edge``)
proves what your settled trades did. Nothing consumed that proof, so the system
*measured* but never *learned*. This module is the missing feedback edge: it
turns the settled track record into a machine-readable **policy** that gates the
next decision.

  1. ``derive_policy`` — from ``learnings.edge_breakdown`` + ``learnings.
     calibration_table``, emit ``blocks`` (category/method groups your record
     proves lose money), ``warnings`` (a net-negative *side* — surfaced, never
     hard-blocked, because side is the strategy axis, not a selection axis), and
     ``haircuts`` (``est_prob`` bands you're overconfident in).
  2. ``apply_policy`` — the pre-trade gate. Given a candidate decision, return
     ALLOW / BLOCK / HAIRCUT with reasons (and a shrunk ``est_prob`` on a haircut).
  3. ``diff_policy`` — what the newest settlements added / removed / changed, for
     the ``cli improve`` report.

Design contract (identical to ``edge.py`` / ``learnings.py``): these functions
are PURE — no ``datetime.now``, no file IO. ``date`` is injected. The honesty
rule is absolute: a group with fewer than ``min_n`` settled trades earns **no
opinion** — the policy never asserts a constraint the sample can't support.

Only the storage helpers at the end of this module access local files.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

from kalshi_toolbox.agent.journal import is_pending
from kalshi_toolbox.agent.learnings import reconcile_outcomes
from kalshi_toolbox.agent.policy_history import evidence_valid
from kalshi_toolbox.agent.settle import settlement_to_record

from kalshi_toolbox.risk.risk_governor import runtime_file
from kalshi_toolbox.utils.records import (
    RecordError, replace_bytes_locked, same_records, stable_copy, writer_lock,
)
from kalshi_toolbox.utils.strict_json import loads

DEFAULT_POLICY_PATH = "data/runtime/edge_policy.json"
# Allow space for the history fingerprints while bounding each local read.
_MAX_POLICY_BYTES = 32 * 1024 * 1024

POLICY_VERSION = 1

# Sample-size gate (mirrors learnings._MIN_N) and the overconfidence threshold
# (mirrors learnings.flag_rules rule (b)): actual >= 10pp below predicted.
DEFAULT_MIN_N = 5
_OVERCONFIDENCE_GAP = 0.10


# ---------------------------------------------------------------------------
# 1. derive_policy — settled tables -> gate-ready rules
# ---------------------------------------------------------------------------

def _losing_blocks(
    table: Dict[str, Dict[str, Any]], dimension: str, min_n: int,
) -> List[Dict[str, Any]]:
    """Every group in ``table`` with n>=min_n and realized pnl<0."""
    out: List[Dict[str, Any]] = []
    for label, stats in table.items():
        n = stats.get("n", 0)
        pnl = float(stats.get("pnl", 0.0) or 0.0)
        if n >= min_n and pnl < 0:
            out.append({
                "dimension": dimension,
                "label": label,
                "reason": (
                    f"{dimension}={label} is net-negative "
                    f"(${pnl:.2f} over {n} settled trades)"
                ),
                "n": n,
                "pnl": round(pnl, 4),
            })
    return out


def derive_policy(
    edge_breakdown: Dict[str, Dict[str, Any]],
    calibration: List[Dict[str, Any]],
    *,
    date: str,
    min_n: int = DEFAULT_MIN_N,
) -> Dict[str, Any]:
    """Derive a gate-ready Edge Policy from the settled-outcome tables. PURE.

    ``edge_breakdown`` is the ``{by_category, by_side, by_method}`` shape emitted
    by ``learnings.edge_breakdown``; ``calibration`` is the list emitted by
    ``learnings.calibration_table``. ``date`` MUST be passed in (never call
    ``datetime.now``) so the output stays deterministic and testable.
    """
    by_category = edge_breakdown.get("by_category", {})
    by_side = edge_breakdown.get("by_side", {})
    by_method = edge_breakdown.get("by_method", {})

    # Hard blocks: category + method losers. NOT side — a net-negative side must
    # not disable the whole strategy (see warnings below).
    blocks = (
        _losing_blocks(by_category, "category", min_n)
        + _losing_blocks(by_method, "method", min_n)
    )

    # Side losers are advisory warnings only.
    warnings = _losing_blocks(by_side, "side", min_n)
    for w in warnings:
        w["reason"] = (
            f"side={w['label']} is net-negative "
            f"(${w['pnl']:.2f} over {w['n']} settled) — check category mix, "
            f"do not disable the side wholesale"
        )

    # Haircuts: overconfident calibration bands.
    haircuts: List[Dict[str, Any]] = []
    for b in calibration:
        n = b.get("n", 0)
        predicted = b.get("predicted")
        actual = b.get("actual")
        if n < min_n or predicted is None or actual is None:
            continue
        gap = float(predicted) - float(actual)
        if gap >= _OVERCONFIDENCE_GAP:
            haircuts.append({
                "band": b.get("bucket"),
                "lo": b.get("lo"),
                "hi": b.get("hi"),
                "shrink_to": round(float(actual), 4),
                "n": n,
                "gap": round(gap, 4),
            })

    # Total settled corpus size (every settled record has exactly one side), for
    # context in the header. NOT the sample behind any one rule — each block /
    # warning / haircut carries its own ``n``.
    settled_n = sum(int(g.get("n", 0)) for g in by_side.values())

    return {
        "meta": {
            "version": POLICY_VERSION,
            "generated_date": date,
            "settled_n": settled_n,
        },
        "blocks": blocks,
        "warnings": warnings,
        "haircuts": haircuts,
    }


# ---------------------------------------------------------------------------
# 2. apply_policy — the pre-trade gate
# ---------------------------------------------------------------------------

def _is_number(v: Any) -> bool:
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:  # a JSON integer too large for a float
        return False


def _block_is_well_formed(rule: Dict[str, Any]) -> bool:
    return rule.get("dimension") in ("category", "method") and isinstance(rule.get("label"), str)


def _warning_is_well_formed(rule: Dict[str, Any]) -> bool:
    return rule.get("dimension") == "side" and isinstance(rule.get("label"), str)


def _haircut_is_well_formed(rule: Dict[str, Any]) -> bool:
    if rule.get("band") is not None and not isinstance(rule["band"], str):
        return False
    shrink_to, lo, hi = rule.get("shrink_to"), rule.get("lo"), rule.get("hi")
    if not (_is_number(shrink_to) and 0.0 <= shrink_to <= 1.0):
        return False
    if lo is None or hi is None:  # _in_band: a band with no edge matches nothing
        return (lo is None or _is_number(lo)) and (hi is None or _is_number(hi))
    return _is_number(lo) and _is_number(hi) and lo <= hi


def policy_is_well_formed(policy: Any) -> bool:
    """True if ``apply_policy`` can read every rule in ``policy``. PURE.

    A missing collection means no rules of that kind (so ``{}`` is an empty
    policy). A collection of the wrong type, or a rule without the fields the
    gate matches on, means the rules are unknown, which is a different thing.
    """
    if not isinstance(policy, dict):
        return False
    meta = policy.get("meta", {})
    if not evidence_valid(meta):
        return False
    if "version" in meta and (type(meta["version"]) is not int or meta["version"] != POLICY_VERSION):
        return False
    for key, rule_ok in (("blocks", _block_is_well_formed),
                         ("warnings", _warning_is_well_formed),
                         ("haircuts", _haircut_is_well_formed)):
        rules = policy.get(key, [])
        if not isinstance(rules, list):
            return False
        if not all(isinstance(r, dict) and rule_ok(r) for r in rules):
            return False
        # A supplied sample size can determine whether the next rebuild
        # keeps a rule. Never let an invalid size silently drop that check.
        if any("n" in r and (type(r["n"]) is not int or r["n"] < 1) for r in rules):
            return False
    return True


def _in_band(p: float, lo: Any, hi: Any) -> bool:
    """Band membership mirrors calibration_table: [lo, hi) with the top edge
    closed so a perfect 1.0 estimate is not dropped."""
    if lo is None or hi is None:
        return False
    lo, hi = float(lo), float(hi)
    return (lo <= p < hi) or (p == hi and hi >= 1.0)


def apply_policy(policy: Dict[str, Any], decision: Dict[str, Any]) -> Dict[str, Any]:
    """Gate one candidate decision against the policy. PURE.

    ``decision``: ``{ticker, side, category, est_prob, method?}``. Returns
    ``{verdict: ALLOW|BLOCK|HAIRCUT, reasons: [...], adjusted_est_prob?}``.
    BLOCK (category/method) takes precedence over HAIRCUT; a matching side
    warning is appended to ``reasons`` but never changes the verdict.
    """
    reasons: List[str] = []
    category = decision.get("category") or ""
    method = decision.get("method") or ""
    side = decision.get("side") or ""

    # Advisory side warnings — collected first, never decisive.
    for w in policy.get("warnings", []):
        if w.get("dimension") == "side" and w.get("label") == side:
            reasons.append(
                f"warning: side={side} — {w.get('reason', 'net-negative')}"
            )

    # Hard blocks win.
    for b in policy.get("blocks", []):
        dim, label = b.get("dimension"), b.get("label")
        if (dim == "category" and label == category) or (dim == "method" and label == method):
            reasons.append(f"blocked: {b.get('reason', f'{dim}={label} loses money')}")
            return {"verdict": "BLOCK", "reasons": reasons}

    # Haircut an overconfident estimate.
    est_prob = decision.get("est_prob")
    if est_prob is not None:
        p = float(est_prob)
        # Haircut bands are disjoint by construction (they come from
        # calibration_table's contiguous, non-overlapping buckets), so the first
        # match is the only match — order is irrelevant to correctness.
        for h in policy.get("haircuts", []):
            if _in_band(p, h.get("lo"), h.get("hi")):
                shrink_to = h.get("shrink_to")
                reasons.append(
                    f"haircut: est_prob {p:.2f} in overconfident band "
                    f"{h.get('band')} — shrink to {shrink_to}"
                )
                return {
                    "verdict": "HAIRCUT",
                    "reasons": reasons,
                    "adjusted_est_prob": shrink_to,
                }

    return {"verdict": "ALLOW", "reasons": reasons}


# ---------------------------------------------------------------------------
# 3. diff_policy — what the newest settlements changed
# ---------------------------------------------------------------------------

def _block_key(b: Dict[str, Any]) -> Any:
    return (b.get("dimension"), b.get("label"))


def diff_policy(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Structural diff of two policies for the ``improve`` report. PURE.

    Returns ``{added_blocks, removed_blocks, changed_haircuts}``.
    ``changed_haircuts`` reports bands whose ``shrink_to`` moved (or that
    appeared / disappeared).
    """
    old_blocks = {_block_key(b): b for b in old.get("blocks", [])}
    new_blocks = {_block_key(b): b for b in new.get("blocks", [])}
    added_blocks = [b for k, b in new_blocks.items() if k not in old_blocks]
    removed_blocks = [b for k, b in old_blocks.items() if k not in new_blocks]

    old_hc = {h.get("band"): h for h in old.get("haircuts", [])}
    new_hc = {h.get("band"): h for h in new.get("haircuts", [])}
    changed_haircuts: List[Dict[str, Any]] = []
    for band in set(old_hc) | set(new_hc):
        o = old_hc.get(band)
        n = new_hc.get(band)
        o_shrink = o.get("shrink_to") if o else None
        n_shrink = n.get("shrink_to") if n else None
        if o_shrink != n_shrink:
            changed_haircuts.append({
                "band": band,
                "was": o_shrink,
                "now": n_shrink,
            })

    return {
        "added_blocks": added_blocks,
        "removed_blocks": removed_blocks,
        "changed_haircuts": changed_haircuts,
    }


# ---------------------------------------------------------------------------
# 4. build_settled_records — compose the settled corpus the policy learns from
# ---------------------------------------------------------------------------

def merge_settlement_records(
    reconciled: List[Dict[str, Any]],
    settlements: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Union an ALREADY-reconciled journal with settlement-derived records.

    A ticker with a reconciled journal outcome is NOT re-added from settlements,
    so nothing is double-counted. Callers that have already reconciled (e.g.
    ``cli improve``, which reconciles once for the journal write-back) pass their
    reconciled list here to avoid reconciling twice. PURE.
    """
    # Unattributed, voided and pending orders cannot hide a settlement. Use
    # its dollars once, without assigning the operator's method or prediction.
    journaled = {r.get("ticker") for r in reconciled if r.get("outcome") and not is_pending(r)}
    extra: List[Dict[str, Any]] = []
    for s in settlements:
        rec = settlement_to_record(s)
        if rec and rec.get("ticker") not in journaled:
            extra.append(rec)
            journaled.add(rec.get("ticker"))
    return reconciled + extra


def build_settled_records(
    journal_records: List[Dict[str, Any]],
    settlements: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Union the two ground-truth sources into one settled-records list.

    The reconciled journal is authoritative for tickers I actually journaled (it
    carries my ``est_prob`` and my ``category``, so it feeds both blocks and
    calibration/haircuts). Authoritative settlements fill in every *other* market
    I held — real outcomes with a derived series category, feeding blocks and
    side-warnings. Delegates to already-tested pure functions; ``settlements``
    must be in ``settlement_pnl`` (normalized) shape.
    """
    reconciled, _ = reconcile_outcomes(journal_records, settlements)
    return merge_settlement_records(reconciled, settlements)


# ---------------------------------------------------------------------------
# 5. Policy store — IO layer (the ONLY non-pure functions here)
# ---------------------------------------------------------------------------

_UNSET = object()


def load_policy(
    path: str = DEFAULT_POLICY_PATH, *, strict: bool = False
) -> Optional[Dict[str, Any]]:
    """Strict callers distinguish a missing file from an unreadable gate."""
    p = runtime_file(DEFAULT_POLICY_PATH, path)
    try:
        with stable_copy(p, _MAX_POLICY_BYTES, missing_ok=True) as data:
            if data is None:
                return None
            policy = loads(data.decode("utf-8"), exact_numbers=True)
            if not policy_is_well_formed(policy):
                raise ValueError
        return policy
    except (ValueError, OSError, RecursionError):
        if strict:
            raise RecordError("Saved gate is unreadable. Preserve and inspect it privately.") from None
        return None


def policy_matches(path: str, expected: Optional[dict]) -> bool:
    """Compare typed values, including absence, after asynchronous reads."""
    try:
        current = load_policy(path, strict=True)
        if current is None or expected is None:
            return current is expected
        return same_records([current], [expected])
    except (RecordError, ValueError, OSError, RecursionError):
        return False


def save_policy(
    policy: Dict[str, Any], path: str = DEFAULT_POLICY_PATH, *, expected=_UNSET
) -> None:
    """Validate before replacing, checking an optional prior version under lock."""
    p = runtime_file(DEFAULT_POLICY_PATH, path).absolute()
    try:
        encoded = json.dumps(policy, indent=2, allow_nan=False).encode("utf-8")
        if len(encoded) > _MAX_POLICY_BYTES:
            raise ValueError
        proposed = loads(encoded, exact_numbers=True)
        if not policy_is_well_formed(proposed):
            raise ValueError
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise RecordError("Refusing to save an invalid policy") from None

    with writer_lock(p):
        if expected is _UNSET:
            expected = load_policy(str(p), strict=True)
        elif policy_matches(str(p), expected) is not True:
            raise RecordError("Saved gate changed during review. Reconcile before retrying.")
        # Recheck after the temporary file is synced. An uncoordinated
        # edit could have landed between the first read and the write.
        replace_bytes_locked(p, encoded, unchanged=lambda: policy_matches(str(p), expected))
        if policy_matches(str(p), proposed) is not True:
            raise RecordError("Cannot confirm the saved gate. Inspect it before trying again.")
