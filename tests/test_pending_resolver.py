"""resolve_pending: fake read-only client, one test per branch (each fails if its branch is wrong)."""
import asyncio
from decimal import Decimal

import pytest

from kalshi_toolbox.agent.journal import is_pending
from kalshi_toolbox.agent.learnings import reconcile_outcomes
from kalshi_toolbox.agent.pending import resolve_pending


def _rec(coid="c-1"):
    return {"ts": "2026-10-01T00:00:00+00:00", "ticker": "KXP-1", "side": "no", "action": "buy",
            "count": 10, "price": 0.90, "order_id": None, "outcome": None, "status": "pending",
            "order_outcome": "outcome_unknown", "client_order_id": coid}


class FakeClient:
    """Read-only: only get_orders / get_historical_orders exist, so any write would AttributeError."""
    def __init__(self, live=(), archived=(), fail=False, live_cursor=None):
        self.live, self.archived, self.fail, self.live_cursor = list(live), list(archived), fail, live_cursor

    async def get_orders(self, ticker=None, limit=None, cursor=None, status=None):
        if self.fail:
            raise RuntimeError("503")
        return {"orders": self.live, "cursor": self.live_cursor}

    async def get_historical_orders(self, ticker, limit=None, cursor=None):
        if self.fail:
            raise RuntimeError("503")
        return {"orders": self.archived, "cursor": None}


def _order(fill, status, coid="c-1", price="0.88"):
    return {"order_id": "oid-9", "client_order_id": coid, "status": status,
            "ticker": "KXP-1", "outcome_side": "no", "book_side": "ask",
            "fill_count_fp": fill, "no_price_dollars": price,
            "taker_fill_cost_dollars": str(Decimal(fill) * Decimal("0.88")),
            "maker_fill_cost_dollars": "0.0000"}


def _run(recs, client):
    return asyncio.run(resolve_pending(recs, client))


def test_filled_records_real_order_and_becomes_open_record():
    (r,), ch = _run([_rec()], FakeClient(live=[_order("7.00", "canceled")]))
    assert r["order_id"] == "oid-9" and r["count"] == 7 and r["price"] == 0.88
    assert r["original_count"] == 10 and not is_pending(r) and not r.get("voided")
    assert "order_outcome" not in r and len(ch) == 1
    # 7 at $0.88 cost $6.16. The fee is a separate cash movement.
    settlement = {"ticker": "KXP-1", "event": "KXP-1", "held_side": "no",
        "count": 7, "won": True, "result": "no", "cost": 6.16, "revenue": 7.0, "fee": 0.04,
        "pnl": 0.8, "settled_time": "2026-10-02T00:00:00+00:00"}
    out, newly = reconcile_outcomes([r], [settlement])
    assert newly == 1 and out[0]["outcome"]["pnl"] == 0.8
    assert reconcile_outcomes([r], [dict(settlement, cost=6.2, fee=0.0)]) == ([r], 0)


def test_filled_found_in_archive():
    (r,), _ = _run([dict(_rec(), submission_route="mcp")], FakeClient(archived=[_order("10.00", "executed")]))
    assert r["order_id"] == "oid-9" and r["count"] == 10 and "original_count" not in r
    assert r["submission_route"] == "mcp"


def test_zero_fill_canceled_is_voided():
    (r,), ch = _run([_rec()], FakeClient(live=[_order("0.00", "canceled")]))
    assert r["voided"] is True and r["order_id"] == "oid-9" and ch[0]["change"] == "voided (canceled)"
    assert not is_pending(r) and "order_outcome" not in r


def test_zero_fill_expired_is_voided():
    (r,), _ = _run([_rec()], FakeClient(archived=[_order("0.00", "expired")]))
    assert r["voided"] is True


def test_zero_fill_resting_stays_pending():
    (r,), ch = _run([_rec()], FakeClient(live=[_order("0.00", "resting")]))
    assert is_pending(r) and not r.get("voided") and ch == []


def test_absent_after_all_pages_remains_pending_until_a_later_receipt():
    (r,), ch = _run([_rec()], FakeClient(live=[_order("5.00", "executed", coid="other")]))
    assert ch == [] and r == _rec() and is_pending(r)
    (later,), changes = _run([r], FakeClient(archived=[_order("7.50", "canceled")]))
    assert later["count"] == 7.5 and later["order_id"] == "oid-9"
    assert not is_pending(later) and len(changes) == 1


def test_read_failure_stays_pending():
    (r,), ch = _run([_rec()], FakeClient(fail=True))
    assert is_pending(r) and not r.get("voided") and ch == []


def test_one_request_cannot_resolve_to_conflicting_orders_across_the_cutoff():
    recent = _order("10.00", "executed")
    archive = dict(recent, order_id="second-receipt")
    for client in (FakeClient(live=[recent, archive]), FakeClient(live=[recent], archived=[archive])):
        rows, changes = _run([_rec()], client)
        assert rows == [_rec()] and changes == []
    (recovered,), _ = _run([_rec()], FakeClient(live=[recent], archived=[recent]))
    assert recovered["order_id"] == "oid-9" and not is_pending(recovered)


def test_page_cap_stays_pending():
    (r,), ch = _run([_rec()], FakeClient(live=[], live_cursor="more"))  # cursor never ends
    assert is_pending(r) and not r.get("voided") and ch == []


def test_unreadable_fill_stays_pending():
    bad = _order("0.00", "canceled")
    del bad["fill_count_fp"]
    (r,), ch = _run([_rec()], FakeClient(live=[bad]))
    assert is_pending(r) and ch == []


def test_non_pending_and_input_untouched():
    normal = {"ticker": "KXC-1", "order_id": "o", "outcome": None, "count": 1, "price": 0.5}
    pend = _rec()
    snapshot = dict(pend)
    out, ch = _run([normal, pend], FakeClient(live=[_order("10.00", "executed")]))
    assert out[0] is normal and pend == snapshot and len(ch) == 1


def test_resting_partial_stays_pending():
    (r,), ch = _run([_rec()], FakeClient(live=[_order("4.00", "resting")]))
    assert is_pending(r) and r["order_id"] is None and ch == []


def test_full_count_does_not_prove_finality():
    assert _run([_rec()], FakeClient(live=[_order("10.00", "resting")])) == ([_rec()], [])


def test_canceled_after_partial_resolves_with_partial_count():
    (r,), _ = _run([_rec()], FakeClient(live=[_order("4.00", "canceled")]))
    assert r["count"] == 4 and r["original_count"] == 10 and not is_pending(r)


def test_average_fill_price_from_fill_costs():
    o = _order("10.00", "executed", price="0.90")
    o.update(taker_fill_cost_dollars="3.00", maker_fill_cost_dollars="5.50")
    (r,), _ = _run([_rec()], FakeClient(live=[o]))
    assert r["price"] == 0.85


def test_missing_or_malformed_cost_cannot_be_replaced_by_a_limit():
    o = _order("10.00", "executed")
    del o["taker_fill_cost_dollars"]
    assert _run([_rec()], FakeClient(live=[o])) == ([_rec()], [])
    o.update(taker_fill_cost_dollars="nan", maker_fill_cost_dollars="1.0")
    assert _run([_rec()], FakeClient(live=[o])) == ([_rec()], [])


def test_cli_fills_resolves_pending_and_persists(tmp_path, monkeypatch, capsys):
    import argparse
    import json

    from kalshi_toolbox import cli
    import kalshi_toolbox.clients.kalshi_client as kc
    from kalshi_toolbox.agent.journal import load_journal, write_journal

    monkeypatch.chdir(tmp_path)
    write_journal([_rec()])

    class CliClient(FakeClient):
        async def get_orders(self, **kw):
            if kw.get("status") == "resting":
                return {"orders": [], "cursor": ""}
            return await super().get_orders(**kw)

        async def get_fills(self, **kw):
            return {"fills": []}

        async def close(self):
            pass

    live = _order("10.00", "executed")
    monkeypatch.setattr(kc, "KalshiClient", lambda: CliClient(live=[live]))
    cli.cmd_fills(argparse.Namespace(dry=False))
    (r,) = load_journal()
    assert r["order_id"] == "oid-9" and not is_pending(r)
    assert json.loads(capsys.readouterr().out)["written"] is True


def test_fractional_fill_keeps_the_float_count():
    (r,), _ = _run([_rec()], FakeClient(live=[_order("2.50", "canceled")]))
    assert r["count"] == 2.5 and r["original_count"] == 10
    (r,), _ = _run([_rec()], FakeClient(live=[_order("10.00", "executed")]))
    assert r["count"] == 10 and isinstance(r["count"], int)


def test_zero_fill_canceled_with_cost_fields_is_voided_not_a_crash():
    o = _order("0.00", "canceled")
    assert o["taker_fill_cost_dollars"] == "0.0000"  # as the real API sends it
    (r,), ch = _run([_rec()], FakeClient(live=[o]))
    assert r["voided"] is True and ch[0]["change"] == "voided (canceled)"


def test_zero_fill_resting_with_cost_fields_stays_pending_not_a_crash():
    (r,), ch = _run([_rec()], FakeClient(live=[_order("0.00", "resting")]))
    assert is_pending(r) and not r.get("voided") and ch == []


def test_missing_side_price_and_bad_costs_keep_the_hold():
    o = _order("10.00", "executed")
    del o["no_price_dollars"]
    o.update(taker_fill_cost_dollars="oops", maker_fill_cost_dollars="1.0")
    assert _run([_rec()], FakeClient(live=[o])) == ([_rec()], [])


def test_zero_costs_with_fill_cannot_establish_a_fill_price():
    o = dict(_order("10.00", "executed"), taker_fill_cost_dollars="0.0000")
    assert _run([_rec()], FakeClient(live=[o])) == ([_rec()], [])


def test_executed_below_intended_still_resolves():
    (r,), _ = _run([_rec()], FakeClient(live=[_order("4.00", "executed")]))
    assert r["count"] == 4 and r["original_count"] == 10 and not is_pending(r)


def test_zero_fill_with_a_nonzero_cost_requires_review():
    o = dict(_order("0.00", "canceled"), taker_fill_cost_dollars="0.0100")
    assert _run([_rec()], FakeClient(live=[o])) == ([_rec()], [])


@pytest.mark.parametrize("overrides", [
    {"ticker": "other"}, {"ticker": None}, {"order_id": " "}, {"order_id": True},
    {"subaccount_number": 1}, {"subaccount": False}, {"exchange_index": 1},
    {"outcome_side": "yes"}, {"book_side": "bid"}, {"book_side": "bid", "outcome_side": "yes"},
    {"fill_count_fp": True}, {"fill_count_fp": "10.01"}, {"fill_count_fp": "1e1"},
    {"initial_count_fp": "20.00"}, {"remaining_count_fp": "0.01"},
    {"no_price_dollars": "0.99"}, {"yes_price_dollars": "0.05"},
    {"no_price_dollars": "0.00"}, {"taker_fill_cost_dollars": "9.10"},
    {"status": "pending"}, {"status": "live"}, {"status": "resting"},
])
def test_conflicting_identity_or_amount_never_releases_the_hold(overrides):
    order = dict(_order("10.00", "executed"), **overrides)
    assert _run([_rec()], FakeClient(live=[order])) == ([_rec()], [])


def test_request_and_order_ids_can_only_be_claimed_once_across_the_journal():
    for other in (_rec(), dict(_rec("c-2"), status="filled", order_id="oid-9"), _rec("c-2")):
        rows = [_rec(), other]
        live = [_order("10.00", "executed"), _order("10.00", "executed", "c-2")]
        assert _run(rows, FakeClient(live=live)) == (rows, [])


@pytest.mark.parametrize("reverse", [True, False])
def test_other_request_claims_the_same_order_without_a_local_row(reverse):
    found = _order("10.00", "executed")
    other = dict(found, client_order_id="untracked")
    live, archive = (found, other) if reverse else (other, found)
    assert _run([_rec()], FakeClient(live=[live], archived=[archive])) == ([_rec()], [])


@pytest.mark.parametrize("index", [3, True, False, "0", None])
def test_journal_from_another_exchange_cannot_use_default_partition_receipt(index):
    record = dict(_rec(), exchange_index=index)
    client = FakeClient(live=[_order("10.00", "executed")])
    assert _run([record], client) == ([record], [])


def test_pending_sale_needs_evidence_of_proceeds_on_the_original_leg():
    rec = dict(_rec(), action="sell", price=0.80)
    order = dict(_order("4.00", "canceled"), outcome_side="yes", book_side="bid")
    assert _run([rec], FakeClient(live=[order])) == ([rec], [])
    order["average_fill_price"] = "0.1100"
    (result,), _ = _run([rec], FakeClient(live=[order]))
    assert not is_pending(result) and result["price"] == 0.89 and result["count"] == 4


def test_simulated_records_stay_out_of_account_recovery():
    rec = dict(_rec(), submission_route="simulation")
    assert _run([rec], FakeClient(live=[_order("10.00", "executed")])) == ([rec], [])


def test_a_negative_or_infinite_fill_stays_pending():
    for fill in ("-1.00", "inf", "nan"):
        for status in ("executed", "canceled"):  # canceled: must not read as zero fills and void
            rec = _rec()
            recs, changes = _run([rec], FakeClient(live=[_order(fill, status)]))
            assert recs == [rec] and changes == [], (fill, status)


def test_a_fill_with_no_order_id_stays_pending():
    order = _order("10.00", "executed")
    del order["order_id"]
    rec = _rec()
    assert _run([rec], FakeClient(live=[order])) == ([rec], [])


def test_a_fill_with_no_readable_price_stays_pending():
    order = _order("10.00", "executed", price=None)
    del order["taker_fill_cost_dollars"]
    rec = _rec()
    del rec["price"]
    assert _run([rec], FakeClient(live=[order])) == ([rec], [])


def test_a_fill_whose_price_is_not_finite_stays_pending():
    order = _order("10.00", "executed", price="inf")
    rec = _rec()
    assert _run([rec], FakeClient(live=[order])) == ([rec], [])
