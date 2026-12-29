"""Tests for the Edge Policy — the component that closes the self-improvement
loop by turning the settled track record into a pre-trade gate.

Pure-function tests with in-memory fixtures (no network, no live Kalshi, no IO).
They cover:
  - derive_policy: losing category/method -> block; losing side -> warning (never
    a hard block); overconfident est_prob band -> haircut; thin data -> silence.
  - apply_policy: BLOCK on a matching category/method; HAIRCUT (with a shrunk
    est_prob) inside a haircut band; ALLOW otherwise; side warnings annotate but
    never flip the verdict.
  - diff_policy: what the newest settlements added / removed / changed.

The inputs mirror the real shapes emitted by ``learnings.edge_breakdown`` and
``learnings.calibration_table`` so the policy stays a thin, honest consumer.
"""
import json

from kalshi_toolbox.agent.learnings import edge_breakdown
from kalshi_toolbox.agent.policy import (
    derive_policy, apply_policy, diff_policy, build_settled_records, policy_is_well_formed,
)


# ---------------------------------------------------------------------------
# Fixtures — shaped exactly like learnings.edge_breakdown / calibration_table
# ---------------------------------------------------------------------------

def _edge_breakdown(by_category=None, by_side=None, by_method=None):
    return {
        "by_category": by_category or {},
        "by_side": by_side or {},
        "by_method": by_method or {},
    }


def _grp(n, pnl, win_rate=None, realized_edge=None, avg_entry_edge=None):
    return {
        "n": n, "win_rate": win_rate, "pnl": pnl,
        "avg_entry_edge": avg_entry_edge, "realized_edge": realized_edge,
    }


def _calib(bucket, lo, hi, n, predicted, actual):
    return {"bucket": bucket, "lo": lo, "hi": hi, "n": n,
            "predicted": predicted, "actual": actual}


DATE = "2026-06-30"


# ---------------------------------------------------------------------------
# derive_policy — blocks
# ---------------------------------------------------------------------------

def test_losing_category_with_enough_data_becomes_a_block():
    eb = _edge_breakdown(by_category={"economics": _grp(n=8, pnl=-12.30)})
    policy = derive_policy(eb, [], date=DATE)
    blocks = policy["blocks"]
    assert len(blocks) == 1
    assert blocks[0]["dimension"] == "category"
    assert blocks[0]["label"] == "economics"
    assert blocks[0]["n"] == 8
    assert blocks[0]["pnl"] == -12.30


def test_losing_method_also_becomes_a_block():
    eb = _edge_breakdown(by_method={"workflow": _grp(n=6, pnl=-4.0)})
    policy = derive_policy(eb, [], date=DATE)
    assert any(b["dimension"] == "method" and b["label"] == "workflow"
               for b in policy["blocks"])


def test_thin_category_earns_no_block():
    # n below the min_n gate -> no opinion, silence. The honesty rule.
    eb = _edge_breakdown(by_category={"aliens": _grp(n=4, pnl=-99.0)})
    policy = derive_policy(eb, [], date=DATE)
    assert policy["blocks"] == []


def test_profitable_category_earns_no_block():
    eb = _edge_breakdown(by_category={"aliens": _grp(n=20, pnl=15.0)})
    policy = derive_policy(eb, [], date=DATE)
    assert policy["blocks"] == []


# ---------------------------------------------------------------------------
# derive_policy — side is a warning, never a hard block
# ---------------------------------------------------------------------------

def test_losing_side_becomes_a_warning_not_a_block():
    # NO is net-negative but that must NOT hard-block the whole strategy.
    eb = _edge_breakdown(by_side={"no": _grp(n=40, pnl=-59.0, win_rate=0.79)})
    policy = derive_policy(eb, [], date=DATE)
    assert policy["blocks"] == []
    assert len(policy["warnings"]) == 1
    assert policy["warnings"][0]["dimension"] == "side"
    assert policy["warnings"][0]["label"] == "no"


# ---------------------------------------------------------------------------
# derive_policy — haircuts from overconfident calibration bands
# ---------------------------------------------------------------------------

def test_overconfident_band_becomes_a_haircut():
    calib = [_calib("[0.90,0.95]", 0.90, 0.95, n=6, predicted=0.92, actual=0.72)]
    policy = derive_policy(_edge_breakdown(), calib, date=DATE)
    hc = policy["haircuts"]
    assert len(hc) == 1
    assert hc[0]["band"] == "[0.90,0.95]"
    assert hc[0]["shrink_to"] == 0.72
    assert abs(hc[0]["gap"] - 0.20) < 1e-9


def test_well_calibrated_band_earns_no_haircut():
    calib = [_calib("[0.95,0.99]", 0.95, 0.99, n=10, predicted=0.97, actual=0.96)]
    policy = derive_policy(_edge_breakdown(), calib, date=DATE)
    assert policy["haircuts"] == []


def test_thin_band_earns_no_haircut():
    calib = [_calib("[0.90,0.95]", 0.90, 0.95, n=3, predicted=0.92, actual=0.10)]
    policy = derive_policy(_edge_breakdown(), calib, date=DATE)
    assert policy["haircuts"] == []


def test_meta_records_settled_n_from_side_totals():
    eb = _edge_breakdown(by_side={"no": _grp(n=40, pnl=-59.0),
                                  "yes": _grp(n=12, pnl=3.0)})
    policy = derive_policy(eb, [], date=DATE)
    assert policy["meta"]["settled_n"] == 52
    assert policy["meta"]["generated_date"] == DATE


# ---------------------------------------------------------------------------
# apply_policy — the gate
# ---------------------------------------------------------------------------

def _policy(blocks=None, warnings=None, haircuts=None):
    return {
        "meta": {"version": 1, "generated_date": DATE, "settled_n": 0},
        "blocks": blocks or [],
        "warnings": warnings or [],
        "haircuts": haircuts or [],
    }


def test_apply_blocks_a_decision_in_a_blocked_category():
    policy = _policy(blocks=[{"dimension": "category", "label": "economics",
                              "reason": "losing", "n": 8, "pnl": -12.3}])
    verdict = apply_policy(policy, {"ticker": "KXCPI-1", "side": "no",
                                    "category": "economics", "est_prob": 0.97})
    assert verdict["verdict"] == "BLOCK"
    assert verdict["reasons"]


def test_apply_allows_a_decision_in_an_unblocked_category():
    policy = _policy(blocks=[{"dimension": "category", "label": "economics",
                              "reason": "losing", "n": 8, "pnl": -12.3}])
    verdict = apply_policy(policy, {"ticker": "KXALIENS-27", "side": "no",
                                    "category": "aliens", "est_prob": 0.97})
    assert verdict["verdict"] == "ALLOW"


def test_apply_haircuts_an_overconfident_estimate():
    policy = _policy(haircuts=[{"band": "[0.90,0.95]", "lo": 0.90, "hi": 0.95,
                                "shrink_to": 0.72, "n": 6, "gap": 0.20}])
    verdict = apply_policy(policy, {"ticker": "T", "side": "no",
                                    "category": "x", "est_prob": 0.93})
    assert verdict["verdict"] == "HAIRCUT"
    assert verdict["adjusted_est_prob"] == 0.72


def test_apply_block_wins_over_haircut():
    policy = _policy(
        blocks=[{"dimension": "category", "label": "economics", "reason": "x",
                 "n": 8, "pnl": -1.0}],
        haircuts=[{"band": "[0.90,0.95]", "lo": 0.90, "hi": 0.95,
                   "shrink_to": 0.72, "n": 6, "gap": 0.20}],
    )
    verdict = apply_policy(policy, {"ticker": "T", "side": "no",
                                    "category": "economics", "est_prob": 0.93})
    assert verdict["verdict"] == "BLOCK"


def test_apply_side_warning_annotates_but_does_not_block():
    policy = _policy(warnings=[{"dimension": "side", "label": "no",
                                "reason": "net-negative", "n": 40, "pnl": -59.0}])
    verdict = apply_policy(policy, {"ticker": "T", "side": "no",
                                    "category": "aliens", "est_prob": 0.97})
    assert verdict["verdict"] == "ALLOW"
    assert any("no" in r for r in verdict["reasons"])


def test_apply_on_empty_policy_allows():
    verdict = apply_policy(_policy(), {"ticker": "T", "side": "no",
                                       "category": "x", "est_prob": 0.9})
    assert verdict["verdict"] == "ALLOW"


# ---------------------------------------------------------------------------
# diff_policy — what the newest settlements changed
# ---------------------------------------------------------------------------

def test_diff_detects_added_and_removed_blocks():
    old = _policy(blocks=[{"dimension": "category", "label": "sports",
                           "reason": "x", "n": 6, "pnl": -3.0}])
    new = _policy(blocks=[{"dimension": "category", "label": "economics",
                           "reason": "x", "n": 8, "pnl": -12.0}])
    d = diff_policy(old, new)
    assert [b["label"] for b in d["added_blocks"]] == ["economics"]
    assert [b["label"] for b in d["removed_blocks"]] == ["sports"]


def test_diff_of_identical_policies_is_empty():
    p = _policy(blocks=[{"dimension": "category", "label": "economics",
                         "reason": "x", "n": 8, "pnl": -12.0}])
    d = diff_policy(p, p)
    assert d["added_blocks"] == []
    assert d["removed_blocks"] == []
    assert d["changed_haircuts"] == []


# ---------------------------------------------------------------------------
# build_settled_records — union of reconciled journal + settlement records
# ---------------------------------------------------------------------------

def _norm_settlement(ticker, held_side, result, pnl):
    return {"ticker": ticker, "event": ticker, "held_side": held_side,
            "count": 10, "won": held_side == result, "result": result,
            "cost": 3.0, "revenue": 0.0, "fee": 0.0, "pnl": pnl,
            "settled_time": "2026-06-20T00:00:00Z"}


def test_build_settled_records_unions_journal_and_settlements():
    # One journaled ticker (also settled) + one settlement-only ticker.
    journal = [{"ts": "t", "strategy": "claude", "ticker": "KXALIENS-27",
                "side": "no", "action": "buy", "count": 10, "price": 0.9,
                "est_prob": 0.99, "edge": 0.09, "rationale": "", "category": "aliens",
                "order_id": "o", "outcome": None}]
    settlements = [_norm_settlement("KXALIENS-27", "no", "no", 0.8),
                   _norm_settlement("KXCPI-26JUN", "yes", "no", -3.0)]
    recs = build_settled_records(journal, settlements)
    by_ticker = {r["ticker"]: r for r in recs}
    # Journaled ticker keeps MY category (not the derived series) and gets an outcome.
    assert by_ticker["KXALIENS-27"]["category"] == "aliens"
    assert by_ticker["KXALIENS-27"]["outcome"]["won"] is True
    # Settlement-only ticker is added with a derived series category.
    assert by_ticker["KXCPI-26JUN"]["category"] == "KXCPI"
    # No double-counting: the journaled ticker appears exactly once.
    assert sum(1 for r in recs if r["ticker"] == "KXALIENS-27") == 1


# ---------------------------------------------------------------------------
# Shipped demo fixture — guards `cli policy --demo` from rotting. The fixture
# MUST always demonstrate all three mechanisms (block, side-warning, haircut).
# ---------------------------------------------------------------------------

def test_demo_fixture_shows_all_three_mechanisms():
    from kalshi_toolbox.agent.policy_demo import sample_records
    from kalshi_toolbox.agent.settle import load_settlements
    from kalshi_toolbox.agent.journal import load_journal
    from kalshi_toolbox.agent.learnings import edge_breakdown, calibration_table

    settlements = load_settlements("tests/fixtures/demo_settlements.jsonl")
    journal = load_journal("tests/fixtures/demo_journal.jsonl")
    assert sample_records() == (journal, settlements)
    records = build_settled_records(journal, settlements)
    policy = derive_policy(edge_breakdown(records), calibration_table(records),
                           date="2026-06-30")

    blocked = {b["label"] for b in policy["blocks"]}
    assert "KXCPI" in blocked and "KXMARCHMAD" in blocked   # losing categories
    assert "KXALIENS" not in blocked                        # winner stays allowed
    assert any(w["label"] == "yes" for w in policy["warnings"])  # side warning
    assert policy["haircuts"], "demo must show an overconfident band"
    assert policy_is_well_formed(policy)


def test_every_policy_derive_policy_writes_is_well_formed():
    # A false refusal would stop live orders, so a real derived policy must pass,
    # after a JSON round trip, whichever rules it holds.
    policy = derive_policy(
        _edge_breakdown(by_category={"KXCPI": _grp(6, -5.0)}, by_side={"no": _grp(9, -1.0)},
                        by_method={"m": _grp(5, -2.0)}),
        [_calib("[0.90,0.95)", 0.90, 0.95, 8, 0.92, 0.70),
         _calib("[0.95,1.00]", 0.95, 1.00, 8, 0.97, 0.0)],
        date=DATE)
    assert policy["blocks"] and policy["warnings"] and len(policy["haircuts"]) == 2
    assert policy_is_well_formed(json.loads(json.dumps(policy)))
    assert policy_is_well_formed(derive_policy(_edge_breakdown(), [], date=DATE))


def test_diff_policy_reports_haircuts_that_moved_appeared_or_disappeared():
    old = {"blocks": [], "haircuts": [
        {"band": "a", "shrink_to": 0.5},
        {"band": "b", "shrink_to": 0.4},
        {"band": "c", "shrink_to": 0.3},
    ]}
    new = {"blocks": [], "haircuts": [
        {"band": "a", "shrink_to": 0.6},
        {"band": "c", "shrink_to": 0.3},
        {"band": "d", "shrink_to": 0.2},
    ]}
    d = diff_policy(old, new)
    assert sorted(d["changed_haircuts"], key=lambda h: h["band"]) == [
        {"band": "a", "was": 0.5, "now": 0.6},
        {"band": "b", "was": 0.4, "now": None},
        {"band": "d", "was": None, "now": 0.2},
    ]
    assert d["added_blocks"] == [] and d["removed_blocks"] == []


# ---------------------------------------------------------------------------
# journaled trades and their settlements must reach the gate under the same label
# ---------------------------------------------------------------------------

def _cpi_losses(n=5):
    return [{"ticker": f"KXCPI-26JUN-{i}", "held_side": "yes", "count": 10, "result": "no",
             "won": False, "cost": 9.0, "revenue": 0.0, "fee": 0.0, "pnl": -9.0,
             "settled_time": "2026-06-20T00:00:00Z"} for i in range(n)]


def _cpi_journal(n=5, **extra):
    return [{"ts": "2026-06-01T00:00:00Z", "ticker": f"KXCPI-26JUN-{i}", "side": "yes", "action": "buy",
             "count": 10, "price": 0.9, "est_prob": None, "edge": None, "category": "",
             "order_id": f"o{i}", "outcome": None, **extra} for i in range(n)]


def _cpi_verdict(journal, settlements):
    records = build_settled_records(journal, settlements)
    policy = derive_policy(edge_breakdown(records), [], date=DATE)
    return policy, apply_policy(policy, {"side": "yes", "category": "KXCPI"})["verdict"]


def test_trades_journaled_without_a_category_block_their_series():
    policy, verdict = _cpi_verdict(_cpi_journal(), _cpi_losses())
    assert [(b["label"], b["pnl"]) for b in policy["blocks"]] == [("KXCPI", -45.0)]
    assert verdict == "BLOCK"


def test_a_voided_record_does_not_hide_the_settlement_on_its_ticker():
    policy, verdict = _cpi_verdict(_cpi_journal(voided=True), _cpi_losses())
    assert policy["meta"]["settled_n"] == 5 and verdict == "BLOCK"


def test_a_voided_record_beside_a_filled_one_counts_the_settlement_once():
    journal = _cpi_journal(voided=True) + _cpi_journal()
    policy, _ = _cpi_verdict(journal, _cpi_losses())
    assert policy["meta"]["settled_n"] == 5 and policy["blocks"][0]["pnl"] == -45.0
