"""Rewriting a copy may add evidence, but must never invent a submission result."""

import copy

import pytest

from kalshi_toolbox.agent.journal import append_decision, load_journal, write_journal
from kalshi_toolbox.agent.order_terms import apply_terminal
from kalshi_toolbox.agent.request_index import entry, index_path
from kalshi_toolbox.utils.records import RecordError, append_locked, writer_lock
from tests.test_request_terms import acknowledged, order, request


def _create(tmp_path, record):
    path = tmp_path / "example.jsonl"
    with writer_lock(path):
        append_locked(path, [record])
        append_locked(index_path(path), [entry(record)])
    return path


def _request(kind):
    row = request(request_index=1)
    if kind == "sell":
        row.update(side="yes", action="sell", price=0.4, reduce_only_ioc=True)
        del row["expiration_ts"]
    return row


def _receipt(kind, quantity):
    evidence = order(fill_count_fp=quantity)
    if kind == "sell":
        del evidence["expiration_time"]
        evidence.update(
            taker_fill_cost_dollars="0", reduce_only=True, time_in_force="immediate_or_cancel"
        )
        if quantity != "0.00":
            evidence["average_fill_price"] = "0.42"
    else:
        evidence["taker_fill_cost_dollars"] = {"0.00": "0", "1.25": "0.625", "5.00": "2.5"}[
            quantity
        ]
    return evidence


def _reject(row):
    return dict(row, status="rejected", order_outcome="rejected", voided=True)


def _state(kind, name):
    row = _request(kind)
    if name == "pending":
        return row
    if name == "rejected":
        return _reject(row)
    if name == "ack":
        return acknowledged(row)
    return apply_terminal(row, _receipt(kind, name), pending=True)[0]


@pytest.mark.parametrize("kind", ["buy", "sell"])
@pytest.mark.parametrize(
    "original,changed",
    [
        ("pending", "ack"),
        ("pending", "rejected"),
        ("rejected", "ack"),
        ("rejected", "5.00"),
        ("ack", "pending"),
        ("ack", "rejected"),
        ("1.25", "ack"),
        ("1.25", "5.00"),
        ("1.25", "0.00"),
        ("0.00", "1.25"),
        ("0.00", "rejected"),
        ("0.00", "ack"),
    ],
)
def test_unverified_changes_cannot_release_or_reassign_an_issued_order(
    tmp_path, kind, original, changed
):
    file = _create(tmp_path, _state(kind, original))
    before = file.read_bytes()
    new = _state(kind, changed)
    with pytest.raises(RecordError):
        write_journal([new], str(file), expected=load_journal(str(file), strict=True))
    assert before == file.read_bytes()


@pytest.mark.parametrize("kind", ["buy", "sell"])
@pytest.mark.parametrize(
    "change",
    [
        "ack_id",
        "final_id",
        "quantity",
        "price",
        "typed_count",
        "voided",
        "receipt",
        "pending_alias",
    ],
)
def test_valid_request_terms_cannot_mask_a_different_fill(tmp_path, kind, change):
    old = _state(kind, "pending" if change == "pending_alias" else "ack")
    file = _create(tmp_path, old)
    before = file.read_bytes()
    new = copy.deepcopy(_state(kind, "1.25"))
    if change == "ack_id":
        new = dict(old, order_id="other")
    elif change == "final_id":
        new["order_id"] = new["terminal_receipt"]["order_id"] = "other"
    elif change == "quantity":
        new["count"] = 2
    elif change == "price":
        new["price"] = 0.49
    elif change == "typed_count":
        new["count"] = True
    elif change == "voided":
        new["voided"] = True
    elif change == "receipt":
        new["terminal_receipt"]["client_order_id"] = "other"
    elif change == "pending_alias":
        new = dict(old)
        del new["status"], new["order_outcome"]
    with pytest.raises(RecordError):
        write_journal([new], str(file))
    assert before == file.read_bytes()


@pytest.mark.parametrize("source", ["pending", "ack"])
@pytest.mark.parametrize("filled", ["0.00", "1.25", "5.00"])
@pytest.mark.parametrize("kind", ["buy", "sell"])
def test_exact_receipt_unlocks_valid_reconciliation_once(tmp_path, source, filled, kind):
    old = _state(kind, source)
    file = _create(tmp_path, old)
    original_index = index_path(file).read_bytes()
    record, _ = apply_terminal(old, _receipt(kind, filled), pending=source == "pending")
    write_journal([record], str(file), expected=[old])
    assert load_journal(str(file), strict=True) == [record]
    later = dict(record, rationale="Operator note")
    if filled != "0.00" and kind == "buy":
        later["outcome"] = {"won": True, "pnl": float(filled) / 2, "pnl_source": "position_match"}
    write_journal([later], str(file), expected=[record])
    assert load_journal(str(file), strict=True) == [later]
    assert index_path(file).read_bytes() == original_index


@pytest.mark.parametrize("method", ["append", "rewrite"])
@pytest.mark.parametrize("key", ["order_id", "client_order_id"])
def test_one_id_cannot_get_a_second_claim_from_older_records(tmp_path, method, key):
    active = _state("buy", "ack")
    file = _create(tmp_path, active)
    extra = dict(ticker="OTHER", side="yes", action="buy", count=1, order_id="other")
    extra[key] = active[key]
    initial = file.read_bytes()
    with pytest.raises(RecordError):
        if method == "append":
            append_decision(extra, str(file))
        else:
            write_journal([active, extra], str(file))
    assert file.read_bytes() == initial


def test_recovered_receipt_must_not_belong_to_an_earlier_order(tmp_path):
    pending = _state("sell", "pending")
    file = _create(tmp_path, pending)
    extra = dict(ticker="OTHER", side="yes", action="buy", count=1, order_id="order")
    append_decision(extra, str(file))
    before = file.read_bytes()
    with pytest.raises(RecordError):
        write_journal([_state("sell", "1.25"), extra], str(file))
    assert before == file.read_bytes()


@pytest.mark.parametrize(
    "field,value",
    [("category", "other"), ("est_prob", 0.8), ("method", "review"), ("policy_note", {})],
)
def test_reconciliation_does_not_relabel_the_original_decision(tmp_path, field, value):
    prior = _state("buy", "1.25")
    file = _create(tmp_path, prior)
    with pytest.raises(RecordError):
        write_journal([dict(prior, **{field: value})], str(file), expected=[prior])
    assert load_journal(str(file), strict=True) == [prior]
