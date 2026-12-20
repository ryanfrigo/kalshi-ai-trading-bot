"""Only fictional local evidence. A matching count alone cannot verify prior policy inputs."""

from copy import deepcopy
from pathlib import Path

import pytest

from kalshi_toolbox.agent.checkup import checkup
from kalshi_toolbox.agent.journal import load_journal, write_journal
from kalshi_toolbox.agent.learnings import reconcile_outcomes
from kalshi_toolbox.agent.policy import load_policy, save_policy
from kalshi_toolbox.agent.policy_history import evidence_for
from kalshi_toolbox.agent.settle import (
    DEFAULT_SETTLEMENTS_PATH,
    load_settlements,
    record_settlements,
)
from kalshi_toolbox.utils.records import replace_records
from tests import test_account_checkup as cases
from tests.test_shared_settlements import BUY, SETTLED

book = cases.book
TODAY = cases.TODAY


def evidence():
    active = load_journal(strict=True)
    account_only = dict(SETTLED, ticker="EXAMPLE-B")
    receipts = [SETTLED, account_only]
    rows, n = reconcile_outcomes([*active, dict(BUY, method="example")], receipts)
    assert n == 1
    record_settlements(receipts)
    write_journal(rows)
    meta = dict(
        generated_date=TODAY.isoformat(),
        journal_settled_n=1,
        settled_n=2,
        evidence=evidence_for(rows, receipts),
    )
    save_policy({"meta": meta, "blocks": []})
    return rows, receipts


def filesystem(root):
    return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


async def test_reordering_changing_notes_or_adding_new_evidence_preserves_prior_coverage(
    book, tmp_path
):
    rows, _ = evidence()
    assert await checkup(book, today=TODAY) == []
    rows[1]["rationale"] = "Fictional revised note"
    write_journal(list(reversed(rows)))
    record_settlements([dict(SETTLED, ticker="EXAMPLE-C")])
    before = filesystem(tmp_path)
    assert await checkup(book, today=TODAY) == []
    assert before == filesystem(tmp_path)


@pytest.mark.parametrize(
    "key,value",
    [
        ("order_id", "replacement"),
        ("method", "other"),
        ("price", 0.26),
        ("category", "changed"),
        ("est_prob", 0.76),
        ("client_order_id", "added"),
    ],
)
async def test_equal_counts_do_not_mask_changed_decisions(book, key, value, tmp_path):
    rows, _ = evidence()
    rows[1][key] = value
    write_journal(rows)
    before = filesystem(tmp_path)
    assert await checkup(book, today=TODAY) == ["history"]
    assert before == filesystem(tmp_path)


@pytest.mark.parametrize("replace", ["missing", "switch", "same ticker", "conflict", "malformed"])
async def test_altered_or_unreadable_account_only_settlements_require_review(
    book, replace, tmp_path
):
    _, receipts = evidence()
    first, second = receipts
    path = Path(DEFAULT_SETTLEMENTS_PATH)
    if replace == "malformed":
        path.write_bytes(b"unreadable\n")
    else:
        rows = {
            "missing": [first],
            "switch": [first, dict(second, ticker="EXAMPLE-D")],
            "same ticker": [first, dict(second, fee=0.024, pnl=1.851)],
            "conflict": [first, second, dict(second, fee=0.024, pnl=1.851)],
        }
        replace_records(path, rows[replace], expected=receipts)
    before = filesystem(tmp_path)
    assert await checkup(book, today=TODAY) == ["history"]
    assert before == filesystem(tmp_path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("won", False),
        ("won", 1),
        ("pnl", 1.850001),
        ("pnl", True),
        ("pnl_source", "allocated_settlement"),
        ("settled_time", "2026-01-01T00:00:00Z"),
    ],
)
async def test_even_consistently_resaved_decisions_must_agree_with_cash(book, field, value):
    rows, receipts = evidence()
    rows[1]["outcome"][field] = value
    write_journal(rows)
    stored = load_policy(strict=True)
    stored["meta"]["evidence"] = evidence_for(rows, receipts)
    save_policy(stored)
    assert await checkup(book, today=TODAY) == ["history"]


@pytest.mark.parametrize(
    "change", ["missing payout", "lost method", "legacy total", "closed order"]
)
async def test_legacy_policy_still_checks_payouts_and_count_floors(book, change):
    rows, receipts = evidence()
    stored = load_policy(strict=True)
    del stored["meta"]["evidence"]
    if change == "missing payout":
        receipts[0] = dict(receipts[0], ticker="EXAMPLE-D")
        replace_records(
            Path(DEFAULT_SETTLEMENTS_PATH), receipts, expected=load_settlements(strict=True)
        )
    elif change == "lost method":
        stored["blocks"] = [{"label": "missing", "dimension": "method", "n": 1}]
    elif change == "legacy total":
        stored["meta"]["settled_n"] = 3
    else:
        # A sale cannot acquire a prediction outcome from a settlement.
        rows[1]["action"] = "sell"
        stored["meta"]["journal_settled_n"] = 0
        write_journal(rows)
    save_policy(stored)
    assert await checkup(book, today=TODAY) == ["history"]


async def test_original_allocation_must_match_for_each_order_even_when_total_pnl_is_unchanged(book):
    active = load_journal(strict=True)
    orders = [dict(BUY, count=1), dict(BUY, count=1.5, order_id="second")]
    rows, n = reconcile_outcomes([*active, *orders], [SETTLED])
    assert n == 2
    record_settlements([SETTLED])
    write_journal(rows)
    assert await checkup(book, today=TODAY) == []
    shifted = deepcopy(rows)
    shifted[1]["outcome"]["pnl"], shifted[2]["outcome"]["pnl"] = (
        rows[2]["outcome"]["pnl"],
        rows[1]["outcome"]["pnl"],
    )
    assert shifted != rows
    write_journal(shifted)
    assert await checkup(book, today=TODAY) == ["history"]


async def test_unassigned_paid_out_market_cannot_explain_current_manual_inventory(book, tmp_path):
    active = load_journal(strict=True)
    position = dict(
        SETTLED,
        ticker=active[0]["ticker"],
        held_side="no",
        result="yes",
        won=False,
        count=2.75,
        revenue=0.0,
        pnl=-0.65,
    )
    record_settlements([position])
    before = filesystem(tmp_path)
    assert await checkup(book, today=TODAY) == ["history"]
    assert before == filesystem(tmp_path)


async def test_consistent_legacy_counts_remain_usable_without_a_fingerprint(book):
    evidence()
    stored = load_policy(strict=True)
    del stored["meta"]["evidence"]
    stored["blocks"] = [{"label": "example", "dimension": "method", "n": 1}]
    save_policy(stored)
    assert await checkup(book, today=TODAY) == []
