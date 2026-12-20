"""Synthetic receipt disagreements must not produce a clean shared-account result."""
from copy import deepcopy
from itertools import permutations

import pytest

from kalshi_toolbox.agent.attribution import review_sources
from kalshi_toolbox.agent.order_terms import apply_terminal
from kalshi_toolbox.agent.pending import apply_receipt
from tests.test_request_terms import acknowledged, order, request
from tests.test_terminal_fills import decision, order as old_order, part


def fill(**change):
    row = dict(ticker="CASE", book_side="ask", fill_id="f", order_id="order", count_fp="0.25")
    return dict(row, **change)


def verified():
    row, _ = apply_receipt(request(), order())
    return row


def conflict(fills, journal, owner=()):
    original = deepcopy((fills, journal, owner))
    result = review_sources(fills, journal, list(owner), totals=True)
    assert (fills, journal, owner) == original
    assert result["review_required"] and "conflict" in result["issues"]
    assert result["observed"] == ["conflict"]
    assert result["journal_routes"] == {}
    assert "other-request" not in str(result)


def test_a_partial_window_is_neither_an_origin_inference_nor_a_terminal_check():
    for row in (acknowledged(request()), verified()):
        for f in (fill(), fill(client_order_id="request")):
            assert review_sources([f, f.copy()], [row], []) == {
                "review_required": False,
                "observed": ["journal_linked"],
                "issues": [],
            }
    # A request reference alone never assigns an execution to a journal.
    r = review_sources([fill(client_order_id="request")], [], [])
    assert r["observed"] == ["unassigned"]


@pytest.mark.parametrize(
    "change",
    [
        dict(order_id="elsewhere"),
        dict(client_order_id="other-request"),
        dict(ticker="ELSE"),
        dict(fill_count_fp="1.24"),
        dict(book_side="bid"),
        dict(status="resting"),
        dict(taker_fill_cost_dollars="0.8"),
        dict(requested_order_type="market"),
        dict(expiration_time=1),
        dict(initial_count_fp="6"),
    ],
)
def test_saved_guarded_receipt_must_agree_if_present(change):
    row = verified()
    row["terminal_receipt"].update(change)
    conflict([fill()], [row])


@pytest.mark.parametrize(
    "change",
    [
        dict(order_outcome="outcome_unknown"),
        dict(order_outcome="rejected"),
        dict(status="rejected"),
        dict(terminal_receipt={}),
        dict(terminal_receipt=None),
        dict(terminal_receipt=[]),
        dict(price=0.51),
        dict(order_type="market"),
    ],
)
def test_unresolved_or_damaged_record_cannot_link(change):
    conflict([fill()], [dict(verified(), **change)])


def test_stripping_the_request_type_does_not_make_a_guarded_receipt_legacy():
    row = verified()
    del row["order_type"]
    conflict([fill()], [row])


def test_quantity_only_legacy_receipt_still_checks_its_terminal_size():
    row, _ = apply_terminal(decision(), old_order(), pending=False)
    assert review_sources([part()], [row], [])["observed"] == ["journal_linked"]
    for change in [dict(fill_count_fp="1"), dict(status="resting"), dict(remaining_count_fp="1")]:
        conflict([part()], [dict(row, terminal_receipt=dict(row["terminal_receipt"], **change))])


def test_guarded_primary_receipt_cannot_label_a_fill_on_another_exchange():
    conflict([fill(exchange_index=1)], [verified()])
    assert review_sources([fill(exchange_index=0)], [verified()], [])["observed"] == [
        "journal_linked"
    ]


def test_fill_requests_can_contradict_an_id_but_cannot_replace_one():
    f = fill(client_order_id="other-request")
    conflict([f], [verified()])
    conflict([f, fill(fill_id="g", client_order_id="request")], [verified()])
    conflict([f, fill(fill_id="g", client_order_id="request")], [], [dict(order_id="order")])
    with pytest.raises(ValueError):
        review_sources([f, fill(client_order_id="request")], [verified()], [])


def test_cross_order_claims_block_both_sides_in_any_order():
    a = fill(client_order_id="request")
    owner = [dict(order_id="manual")]
    b = dict(a, order_id="manual", fill_id="g")
    for first in (fill(), a):
        for pair in permutations([first, b]):
            conflict(list(pair), [verified()], owner)
    for pair in permutations([a, b]):
        conflict(list(pair), [], owner + [dict(order_id="order")])


@pytest.mark.parametrize("rejected", [True, False])
def test_unresolved_or_rejected_request_blocks_owner_claim(rejected):
    row = request()
    if rejected:
        row.update(status="rejected", order_outcome="rejected", voided=True)
    conflict([fill(client_order_id="request")], [row], [dict(order_id="order")])


@pytest.mark.parametrize(
    "change",
    [
        dict(client_order_id=""),
        dict(client_order_id=None),
        dict(client_order_id=[]),
        dict(count=1),
        dict(count=False),
        dict(count=None),
    ],
)
def test_corrupt_optional_fill_fields_cannot_be_discarded(change):
    with pytest.raises(ValueError):
        review_sources([fill(**change)], [verified()], [])


def test_valid_legacy_counts_do_not_break_partial_windows():
    result = review_sources([fill(count=1, count_fp="1.00")], [verified()], [])
    assert not result["review_required"]


@pytest.mark.parametrize("key", ["client_order_id", "terminal_receipt"])
def test_request_evidence_cannot_disappear_after_partial_reconciliation(key):
    row = verified()
    del row[key]
    conflict([fill()], [row])


def test_bad_journal_order_id_does_not_become_a_claim_key():
    with pytest.raises(ValueError):
        review_sources([fill()], [dict(verified(), order_id=[])], [])


def test_corrupt_receipt_through_local_cli_is_redacted_and_read_only(tmp_path, capsys):
    import json
    from tests.test_attribution import run_cmd

    row = verified()
    row["terminal_receipt"]["client_order_id"] = "other-request"
    saved = {
        tmp_path / "journal.jsonl": json.dumps(row),
        tmp_path / "fills.jsonl": json.dumps(fill()),
    }
    for p, body in saved.items():
        p.write_text(body)
    with pytest.raises(SystemExit, match="1"):
        run_cmd(
            "--journal", tmp_path / "journal.jsonl", "--fills", tmp_path / "fills.jsonl", "--json"
        )
    got = capsys.readouterr()
    assert not got.err
    assert json.loads(got.out) == {
        "source": "local",
        "review_required": True,
        "issues": ["conflict"],
        "observed": ["conflict"],
    }
    assert {p: p.read_text() for p in tmp_path.iterdir()} == saved
