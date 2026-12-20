"""`cli.py fills`: a record is voided or shrunk only when the order itself proves it ended.

Fakes only. The Kalshi fake has read methods only, so an order attempt would raise.
"""
import argparse
import json

import pytest

from kalshi_toolbox import cli
import kalshi_toolbox.clients.kalshi_client as kc
from kalshi_toolbox.agent.journal import load_journal, write_journal


def _order(oid="o1", status="canceled", filled="0.00"):
    return {"order_id": oid, "status": status, "fill_count_fp": filled,
            "ticker": f"T-{oid}", "outcome_side": "no", "book_side": "ask"}


class FakeKalshi:
    """Pages get_orders with a cursor, the way the API does."""

    def __init__(self, resting=(), orders=None, orders_reply=None, order_reply=None, order_error=None):
        self.resting = list(resting)
        self.orders = orders or {}
        self.orders_reply = orders_reply
        self.order_reply = order_reply
        self.order_error = order_error
        self.order_asked = []
        self.closed = 0

    async def get_orders(self, status=None, limit=None, cursor=None, ticker=None):
        assert status == "resting"
        if self.orders_reply is not None:
            return self.orders_reply
        size = min(limit or 100, 100)
        start = int(cursor or 0)
        rows = [{"order_id": oid} for oid in self.resting[start:start + size]]
        return {"orders": rows, "cursor": str(start + size) if start + size < len(self.resting) else ""}

    async def get_order(self, order_id):
        self.order_asked.append(order_id)
        if self.order_error:
            raise self.order_error
        if self.order_reply is not None:
            return self.order_reply
        return {"order": self.orders[order_id]}

    async def close(self):
        self.closed += 1


def _record(oid="o1", **extra):
    return {"ticker": f"T-{oid}", "side": "no", "action": "buy", "count": 10, "price": 0.5, "order_id": oid, **extra}


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def _run(records, client, dry=False):
        write_journal(records)
        monkeypatch.setattr(kc, "KalshiClient", lambda: client)
        cli.cmd_fills(argparse.Namespace(dry=dry))
        return json.loads(capsys.readouterr().out)

    return _run


def test_concurrent_append_during_fetch_does_not_lose_the_new_order(run):
    from kalshi_toolbox.agent.journal import append_decision, load_journal
    from kalshi_toolbox.utils.records import RecordError

    class AppendsDuringRead(FakeKalshi):
        async def get_order(self, order_id):
            append_decision(_record("o2"))
            return {"order": _order(order_id)}

    with pytest.raises(RecordError, match="Records changed"):
        run([_record()], AppendsDuringRead())
    assert load_journal() == [_record(), _record("o2")]


def test_a_resting_order_past_the_first_page_is_not_asked_about(run):
    client = FakeKalshi(resting=[f"o{i}" for i in range(150)])
    out = run([_record("o149")], client)
    assert out["changes"] == [] and out["written"] is False
    assert load_journal() == [_record("o149")]
    assert client.order_asked == []


@pytest.mark.parametrize("status", ["canceled", "expired"])
def test_an_order_that_ended_unfilled_is_voided(run, status):
    out = run([_record()], FakeKalshi(orders={"o1": _order(status=status)}))
    assert out["changes"][0]["change"] == "voided (0 fills)" and out["written"] is True
    assert load_journal()[0]["voided"] is True


@pytest.mark.parametrize("reply", [{"cursor": "", "orders": None}, {"cursor": "", "orders": []}])
def test_an_empty_resting_list_cannot_void_a_live_order(run, reply):
    client = FakeKalshi(orders_reply=reply, orders={"o1": _order(status="resting")})
    out = run([_record()], client)
    assert out["changes"] == [] and out["written"] is False
    assert out["skipped_no_evidence"] == [{"ticker": "T-o1", "order_id": "o1"}]
    assert load_journal() == [_record()]


def test_an_empty_resting_list_still_lets_an_ended_order_void(run):
    client = FakeKalshi(orders_reply={"cursor": "", "orders": None}, orders={"o1": _order()})
    assert run([_record()], client)["changes"][0]["change"] == "voided (0 fills)"


@pytest.mark.parametrize("override", [
    {"ticker": "not-mine"}, {"outcome_side": "yes"}, {"subaccount_number": 5},
    {"client_order_id": "other"}, {"fill_count_fp": True}, {"fill_count_fp": "10.01"},
    {"remaining_count_fp": "2.00"}, {"fill_count_fp": "0.00", "taker_fill_cost_dollars": "0.01"},
])
def test_terminal_status_does_not_override_conflicting_evidence(run, override):
    order = dict(_order(), client_order_id="request")
    order.update(override)
    records = [_record(client_order_id="request")]
    out = run(records, FakeKalshi(orders={"o1": order}))
    assert not out["written"] and out["skipped_no_evidence"] and load_journal() == records


def test_one_exchange_order_cannot_void_two_journal_claims(run):
    records = [_record(), _record()]
    out = run(records, FakeKalshi(orders={"o1": _order()}))
    assert not out["written"] and load_journal() == records


class PendingClient(FakeKalshi):
    """First read returns a unique terminal row. The subsequent book may disagree."""
    def __init__(self, result, *, resting=()):
        super().__init__(orders={"o1": result})
        self.terminal = result
        self.resting_rows = list(resting)

    async def get_orders(self, status=None, limit=None, cursor=None, ticker=None):
        return {"orders": self.resting_rows if status == "resting" else [self.terminal], "cursor": ""}

    async def get_historical_orders(self, **kw):
        return {"orders": [], "cursor": ""}


def _unknown():
    return dict(_record(), order_id=None, status="pending", client_order_id="req",
                order_outcome="outcome_unknown", outcome=None)


def _terminal(status="canceled", fill="0.00"):
    return dict(_order(status=status, filled=fill), client_order_id="req",
                no_price_dollars="0.5000", maker_fill_cost_dollars="0.0000",
                taker_fill_cost_dollars=f"{float(fill) * .49:.4f}")


@pytest.mark.parametrize("resting", [
    {"order_id": "o1"}, {"order_id": "o2", "client_order_id": "req"},
    {"order_id": "o1", "client_order_id": "someone-else"},
])
@pytest.mark.parametrize("status,filled", [("canceled", "0.00"), ("executed", "10.00")])
def test_terminal_pending_result_conflicts_with_subsequent_resting_page(run, resting, status, filled):
    client = PendingClient(_terminal(status, filled), resting=[resting])
    records = [_unknown()]
    report = run(records, client)
    assert not report["written"] and not report["changes"]
    assert report["skipped_no_evidence"] and load_journal() == records


@pytest.mark.parametrize("filled", ["0.00", "4.00", "10.00"])
def test_previous_terminal_fill_survives_conflicting_later_cancellation(run, filled):
    assert run([_unknown()], PendingClient(_terminal("executed", "10.00")))["written"]
    before = load_journal()
    assert before[0]["count"] == 10 and before[0]["price"] == .49
    report = run(before, PendingClient(_terminal("canceled", filled)))
    assert not report["written"] and report["skipped_no_evidence"]
    assert load_journal() == before


def test_two_order_ids_cannot_share_a_request_in_the_local_journal(run):
    records = [_record(oid, client_order_id="req") for oid in ("o1", "o2")]
    client = FakeKalshi(orders={oid: dict(_order(oid), client_order_id="req") for oid in ("o1", "o2")})
    assert not run(records, client)["written"]
    assert load_journal() == records and not client.order_asked


@pytest.mark.parametrize("cost,conflict", [("4.900000", False), ("4.9100", True)])
def test_previous_cost_is_compared_in_dollars_without_format_noise(run, cost, conflict):
    assert run([_unknown()], PendingClient(_terminal("executed", "10.00")))["written"]
    before = load_journal()
    changed = dict(_terminal("executed", "10.00"), taker_fill_cost_dollars=cost)
    report = run(before, PendingClient(changed))
    assert not report["written"] and bool(report["skipped_no_evidence"]) == conflict
    assert load_journal() == before


def test_old_order_id_conflicts_with_resting_request_id(run):
    old = [_record(client_order_id="req")]
    client = FakeKalshi(orders_reply={"cursor": "", "orders": [{"order_id": "other", "client_order_id": "req"}]},
                        orders={"o1": _terminal()})
    assert not run(old, client)["written"]
    assert load_journal() == old


def test_previously_verified_partial_cannot_be_replaced_by_zero(run):
    records = [_record(original_count=15)]
    out = run(records, FakeKalshi(orders={"o1": _order()}))
    assert not out["written"] and load_journal() == records


@pytest.mark.parametrize("extra", [
    {"submission_route": "simulation"}, {"status": "pending"}, {"subaccount_number": 1},
    {"exchange_index": 3}, {"exchange_index": False},
])
def test_unverified_scope_does_not_reach_order_lookup(run, extra):
    records = [_record(**extra)]
    client = FakeKalshi(orders={"o1": _order()})
    out = run(records, client)
    assert not client.order_asked and not out["written"] and load_journal() == records


def test_a_canceled_order_with_some_fills_shrinks_to_them(run):
    out = run([_record()], FakeKalshi(orders={"o1": _order(filled="4.00")}))
    assert out["written"] is True
    rec = load_journal()[0]
    assert rec["count"] == 4 and rec["original_count"] == 10 and not rec.get("voided")


def test_a_fully_filled_order_keeps_its_quantity_and_records_terminal_evidence(run):
    client = FakeKalshi(orders={"o1": _order(status="executed", filled="10.00")})
    out = run([_record()], client)
    assert out["written"] and out["checked"] == 1
    saved = load_journal()
    assert saved == [dict(_record(), terminal_receipt={"status": "executed", "fill_count_fp": "10"})]
    assert not run(saved, client)["written"]
    for conflict in [_order(), _order(filled="3.00")]:
        report = run(saved, FakeKalshi(orders={"o1": conflict}))
        assert not report["written"] and report["skipped_no_evidence"]
        assert load_journal() == saved


@pytest.mark.parametrize("reply", [{}, {"cursor": "", "orders": "nope"}, ["orders"]])
def test_a_bad_resting_reply_raises_and_writes_nothing(run, reply):
    client = FakeKalshi(orders_reply=reply)
    with pytest.raises(RuntimeError, match="malformed orders page"):
        run([_record()], client)
    assert load_journal() == [_record()]
    assert client.order_asked == [] and client.closed == 1


@pytest.mark.parametrize("reply", [
    {},
    {"order": None},
    {"order": "nope"},
    {"order": {"status": "canceled", "order_id": "o1"}},
    {"order": {"fill_count_fp": "0.00", "order_id": "o1"}},
    {"order": {"status": "canceled", "fill_count_fp": "0.00"}},
    {"order": _order(oid="other")},
    {"order": _order(status="resting")},
    {"order": _order(status="pending")},
    {"order": _order(status="Canceled")},
    {"order": _order(status="executed")},
    {"order": _order(filled="nan")},
    {"order": _order(filled="-1.00")},
    {"order": _order(filled="lots")},
])
def test_a_reply_that_proves_nothing_leaves_the_record_alone(run, reply):
    out = run([_record()], FakeKalshi(order_reply=reply))
    assert out["changes"] == [] and out["written"] is False
    assert out["skipped_no_evidence"] == [{"ticker": "T-o1", "order_id": "o1"}]
    assert load_journal() == [_record()]


def test_a_failed_order_read_is_no_evidence(run):
    out = run([_record()], FakeKalshi(order_error=RuntimeError("404")))
    assert out["skipped_no_evidence"] == [{"ticker": "T-o1", "order_id": "o1"}]
    assert not load_journal()[0].get("voided")


def test_one_bad_order_does_not_stop_the_next(run):
    class OneFails(FakeKalshi):
        async def get_order(self, order_id):
            if order_id == "bad":
                raise RuntimeError("boom")
            return await super().get_order(order_id)

    out = run([_record("bad"), _record("o1")], OneFails(orders={"o1": _order()}))
    assert [c["order_id"] for c in out["changes"]] == ["o1"]
    assert [s["order_id"] for s in out["skipped_no_evidence"]] == ["bad"]
    assert [bool(r.get("voided")) for r in load_journal()] == [False, True]


def test_dry_reports_the_void_and_writes_nothing(run):
    out = run([_record()], FakeKalshi(orders={"o1": _order()}), dry=True)
    assert out["dry"] is True and out["written"] is False
    assert out["changes"][0]["change"] == "voided (0 fills)"
    assert load_journal() == [_record()]


def test_settled_voided_and_id_less_records_are_not_asked_about(run):
    records = [
        _record("s", outcome={"won": True, "pnl": 1.0}),
        _record("v", voided=True),
        {"ticker": "L", "side": "no", "count": 1, "price": 0.5},
    ]
    client = FakeKalshi()
    out = run(records, client)
    assert out["checked"] == 0 and out["changes"] == []
    assert client.order_asked == [] and client.closed == 1
