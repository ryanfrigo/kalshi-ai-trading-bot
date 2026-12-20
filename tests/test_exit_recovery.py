"""Restart recovery on a fake private ledger. Only in-process GETs are available."""

import asyncio
import sqlite3
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError
from kalshi_toolbox.jobs.execute import reconcile_resting_exit
from kalshi_toolbox.utils.database import DatabaseManager
from tests.test_exit_intents import open_case, read, run

NOW = timezone.utc


class History:
    def __init__(self, order, fills):
        self.order = order
        self.pages = {
            "portfolio/orders": [[order]],
            "historical/orders": [[]],
            "portfolio/fills": [fills],
            "historical/fills": [[]],
        }
        self.requests = []
        self.detail_count = 0
        self.after = None
        self.bad_cursor = None
        self.archived = False

    async def _make_authenticated_request(self, method, path, params):
        self.requests.append((method, path, params))
        assert method == "GET" and params["ticker"] == "FICTION"
        assert params["subaccount"] == 0 and 1 <= params["limit"] <= 1000
        endpoint = path.removeprefix("/trade-api/v2/")
        if endpoint == "portfolio/fills":
            assert params["order_id"] == "fiction-order"
        else:
            assert "order_id" not in params
        n = int(params.get("cursor", "0"))
        pages = self.pages[endpoint]
        page = pages[n]
        if isinstance(page, Exception):
            raise page
        payload = {endpoint.split("/")[-1]: deepcopy(page)}
        if self.bad_cursor != endpoint:
            payload["cursor"] = str(n + 1) if n + 1 < len(pages) else ""
        return payload

    async def get_order(self, oid):
        self.detail_count += 1
        assert oid == "fiction-order"
        if self.archived:
            raise KalshiAPIError("archived", status_code=404)
        row = self.after if self.after and self.detail_count > 1 else self.order
        return {"order": deepcopy(row)}


def fill(ident, qty, *, price="0.65", fee="0.02", side="YES", at=None, **extra):
    yes = Decimal(price) if side == "YES" else 1 - Decimal(price)
    row = dict(
        fill_id=ident,
        trade_id=ident,
        order_id="fiction-order",
        ticker="FICTION",
        book_side="ask" if side == "YES" else "bid",
        yes_price_dollars=str(yes),
        no_price_dollars=str(1 - yes),
        count_fp=str(qty),
        created_time=(at or datetime.now(NOW)).isoformat(),
        is_taker=True,
        fee_cost=fee,
        exchange_index=0,
        subaccount_number=0,
    )
    return dict(row, **extra)


async def pending(tmp_path, *, side="YES", first=0, cap=10, legacy=False):
    db, pos, ex = case = await open_case(tmp_path / "fiction.db", side)
    ex._held_on_side.return_value = cap
    ex.send = lambda kw: None
    await run(case)
    [saved] = read(db)
    [held] = await db.get_open_live_positions()
    if first or legacy:
        # Recreate a pre-migration database. New orders cannot request a resting exit.
        from kalshi_toolbox.utils.exit_receipts import ExitIntent, ExitReceipt

        with sqlite3.connect(db.db_path) as conn:
            conn.execute("UPDATE exit_receipts SET ioc = NULL")
        if first:
            intent = ExitIntent(saved["client_order_id"], Decimal(cap), 60, reduce_only_ioc=False)
            prior = ExitReceipt(
                "resting",
                "fiction-order",
                Decimal(first),
                Decimal(cap - first),
                Decimal("0.62") * first,
                Decimal("0.0123") * first,
                False,
            )
            assert await db.finish_exit(held, intent, prior)
            [held] = await db.get_open_live_positions()
    order = dict(
        order_id="fiction-order",
        client_order_id=saved["client_order_id"],
        ticker="FICTION",
        book_side="ask" if side == "YES" else "bid",
        status="executed",
        yes_price_dollars="0.60" if side == "YES" else "0.40",
        no_price_dollars="0.40" if side == "YES" else "0.60",
        initial_count_fp=str(cap),
        fill_count_fp=str(cap),
        remaining_count_fp="0",
        time_in_force="good_till_canceled" if first or legacy else "immediate_or_cancel",
        reduce_only=not (first or legacy),
        subaccount_number=0,
        exchange_index=0,
    )
    source = History(order, [fill("f1", cap, side=side)])
    return DatabaseManager(db.db_path), held, source


async def review(db, held, source):
    return await reconcile_resting_exit(held, source, db)


async def assert_held(db, held, source):
    before = read(db)
    prior = await db.get_all_trade_logs()
    assert await review(db, held, source) == "unchanged"
    [after] = await db.get_open_live_positions()
    assert after.exit_order_read_failures == (held.exit_order_read_failures or 0) + 1
    assert after == replace(held, exit_order_read_failures=after.exit_order_read_failures)
    assert await db.get_all_trade_logs() == prior and read(db) == before


@pytest.mark.parametrize("side", ["YES", "NO"])
@pytest.mark.parametrize("archive", [False, True])
async def test_timeout_links_all_pages_and_books_actual_sale_once(tmp_path, side, archive):
    db, held, source = await pending(tmp_path, side=side)
    left = fill("left", "4.25", price="0.61", fee="0.051", side=side)
    right = fill("right", "5.75", price="0.67", fee="0.03", side=side, is_taker=False)
    source.order.update(taker_fees_dollars="0.051", maker_fees_dollars="0.030")
    source.pages["portfolio/fills"] = [[], [left]]
    source.pages["historical/fills"] = [
        [dict(left), fill("unrelated", "7", order_id="other")],
        [right],
    ]
    if archive:
        source.archived = True
        source.pages["portfolio/orders"] = [[]]
        source.pages["historical/orders"] = [[], [source.order]]
    assert await review(db, held, source) == "closed"
    assert source.detail_count == 2
    assert all(method == "GET" for method, _, _ in source.requests)
    [receipt] = read(db)
    assert receipt["state"] == "terminal" and receipt["order_id"] == "fiction-order"
    assert Decimal(receipt["proceeds"]) == Decimal("6.445")
    assert Decimal(receipt["fees"]) == Decimal("0.081")
    assert {r["fill_id"] for r in read(db, "SELECT * FROM exit_fills")} == {"left", "right"}
    [sale] = await db.get_all_trade_logs()
    assert sale.quantity == 10 and sale.exit_price == pytest.approx(0.6445)
    assert sale.pnl == pytest.approx(2.445) and sale.strategy is None
    assert await review(db, held, source) == "stale"
    assert (await db.get_all_trade_logs()) == [sale]


async def test_canceled_after_ambiguous_request_is_a_partial_sale_only(tmp_path):
    db, held, source = await pending(tmp_path, cap=6)
    source.order.update(status="canceled", fill_count_fp="2.50")
    source.pages["portfolio/fills"] = [[fill("a", "2.50")]]
    assert await review(db, held, source) == "shrunk"
    [after] = await db.get_open_live_positions()
    assert after.quantity == 7.50 and after.exit_order_id is None
    [sale] = await db.get_all_trade_logs()
    assert sale.quantity == 2.5 and sale.exit_price == 0.65


async def test_terminal_zero_requires_a_complete_absence_of_contradictory_fills(tmp_path):
    db, held, source = await pending(tmp_path)
    source.order.update(status="canceled", fill_count_fp="0")
    await assert_held(db, held, source)
    [held] = await db.get_open_live_positions()
    source.pages["portfolio/fills"] = [[]]
    assert await review(db, held, source) == "cleared"
    [after] = await db.get_open_live_positions()
    assert after.quantity == 10 and not after.exit_order_id and not after.exit_order_read_failures
    assert not await db.get_all_trade_logs()


@pytest.mark.parametrize(
    "issue",
    [
        "no_match",
        "unrelated",
        "duplicate_order",
        "request_conflict",
        "rejected_lookup",
        "wrong_detail",
        "wrong_order",
        "repeat",
        "cap",
        "quantity",
        "side",
        "price",
        "fee",
        "ticker",
        "subaccount",
        "exchange",
        "fill_scope",
        "fill_time",
        "missing_cost",
        "duplicate_fill",
        "fill_count",
        "foreign_fills",
        "changed_during_read",
        "remaining",
        "quantity_alias",
        "wrong_alias",
        "bad_fee",
        "bad_trade",
        "earlier_terminal",
        "missing_cursor",
        "limit_changed",
        "resting_ioc",
        "recovered_ioc",
        "expired",
        "time_alias",
        "fill_fee",
        "fill_trade_conflict",
        "negative_fee",
        "missing_side",
        "limit_as_fill",
    ],
)
async def test_unknown_or_conflicting_evidence_retains_the_original_hold(tmp_path, issue):
    db, held, src = await pending(tmp_path, cap=6)
    order = src.order
    part = src.pages["portfolio/fills"][0][0]
    if issue == "no_match":
        src.pages["portfolio/orders"] = [[]]
    if issue == "unrelated":
        part["order_id"] = "foreign"
    if issue == "duplicate_order":
        src.pages["historical/orders"] = [[dict(order, order_id="extra")]]
    if issue == "request_conflict":
        src.pages["historical/orders"] = [[dict(order, client_order_id="another")]]
    if issue == "rejected_lookup":
        src.pages["historical/fills"] = [[], RuntimeError("unavailable")]
    if issue == "wrong_detail":
        src.order = dict(order, client_order_id="other")
    if issue == "wrong_order":
        src.order = dict(order, order_id="other")
    if issue == "repeat":
        src.pages["historical/fills"] = [[dict(part, fee_cost="0.03")]]
    if issue == "cap":
        order.update(initial_count_fp="7", fill_count_fp="7")
    if issue == "quantity":
        order["fill_count_fp"] = "6.01"
    if issue == "side":
        order["book_side"] = "bid"
    if issue == "price":
        part.update(yes_price_dollars="0.59", no_price_dollars="0.41")
    if issue == "fee":
        order.update(maker_fees_dollars="0.00", taker_fees_dollars="0.03")
    if issue == "ticker":
        part["market_ticker"] = "OTHER"
    if issue == "subaccount":
        order["subaccount_number"] = True
    if issue == "exchange":
        part["exchange_index"] = 1
    if issue == "fill_scope":
        part["subaccount_number"] = 1
    if issue == "fill_time":
        part["created_time"] = (datetime.now(NOW) - timedelta(hours=4)).isoformat()
    if issue == "missing_cost":
        del part["fee_cost"]
    if issue == "duplicate_fill":
        src.pages["historical/fills"] = [[dict(part, order_id="other")]]
    if issue == "fill_count":
        part["count_fp"] = "5.99"
    if issue == "foreign_fills":
        src.pages["historical/fills"] = [[dict(part, ticker="OTHER")]]
    if issue == "changed_during_read":
        src.after = dict(order, status="canceled")
    if issue == "remaining":
        order["remaining_count_fp"] = "1.00"
    if issue == "quantity_alias":
        order["fill_count"] = 4
    if issue == "wrong_alias":
        part["count"] = "3"
    if issue == "bad_fee":
        part["is_taker"] = 1
    if issue == "bad_trade":
        part["trade_id"] = ""
    if issue == "earlier_terminal":
        src.pages["portfolio/orders"] = [[dict(order, status="canceled", fill_count_fp="2")]]
    if issue == "missing_cursor":
        src.bad_cursor = "portfolio/fills"
    if issue == "limit_changed":
        order.update(yes_price_dollars="0.59", no_price_dollars="0.41")
    if issue == "resting_ioc":
        order.update(
            time_in_force="immediate_or_cancel",
            reduce_only=True,
            status="resting",
            fill_count_fp="0",
            remaining_count_fp="6",
        )
    if issue == "recovered_ioc":
        order.update(time_in_force="immediate_or_cancel", reduce_only=False)
    if issue == "expired":
        order["expiration_time"] = 123
    if issue == "time_alias":
        part["ts"] = 1
    if issue == "fill_fee":
        order.update(average_fee_paid="0.12")
    if issue == "fill_trade_conflict":
        part["book_side"] = "bid"
    if issue == "negative_fee":
        part["fee_cost"] = "-0.04"
    if issue == "missing_side":
        del part["book_side"]
    if issue == "limit_as_fill":
        src.pages["portfolio/fills"] = [[]]
    await assert_held(db, held, src)


async def test_partial_at_creation_must_match_the_fill_prefix_even_if_totals_agree(tmp_path):
    db, held, src = await pending(tmp_path, first=2)
    now = datetime.now(NOW)
    a = fill("a", 2, price="0.62", fee="0.0246", at=now - timedelta(microseconds=1))
    b = fill("b", 8, price="0.66", fee="0.10", at=now)
    src.pages["portfolio/fills"] = [[dict(a, yes_price_dollars="0.66", no_price_dollars="0.34"), b]]
    await assert_held(db, held, src)
    [held] = await db.get_open_live_positions()
    src.pages["portfolio/fills"] = [[b, a]]
    assert await review(db, held, src) == "closed"
    logs = await db.get_all_trade_logs()
    assert [(s.quantity, s.exit_price) for s in logs] == [(2, 0.62), (8, 0.66)]
    assert len(read(db, "SELECT * FROM exit_fills")) == 2


async def test_existing_fill_identity_cannot_be_replaced_by_an_equal_amount(tmp_path):
    db, held, src = await pending(tmp_path, legacy=True)
    first = fill("a", 3)
    src.pages["portfolio/fills"] = [[first]]
    src.order.update(status="resting", fill_count_fp="3.00", remaining_count_fp="7.00")
    assert await review(db, held, src) == "shrunk"
    [held] = await db.get_open_live_positions()
    assert held.quantity == 7 and held.exit_order_id == "fiction-order"
    assert await review(db, held, src) == "unchanged"
    src.order.update(status="executed", fill_count_fp="10.00", remaining_count_fp="0.00")
    src.pages["portfolio/fills"] = [
        [dict(first, fill_id="different", trade_id="different"), fill("b", 7)]
    ]
    await assert_held(db, held, src)
    [held] = await db.get_open_live_positions()
    src.pages["portfolio/fills"] = [[first, fill("b", 7)]]
    assert await review(db, held, src) == "closed"
    assert [s.quantity for s in await db.get_all_trade_logs()] == [3, 7]


async def test_fills_are_committed_with_the_ledger_and_never_applied_twice(tmp_path):
    db, held, src = await pending(tmp_path)
    with sqlite3.connect(db.db_path) as conn:
        conn.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON exit_fills BEGIN SELECT RAISE(ABORT,'fixture'); END"
        )
    await assert_held(db, held, src)
    with sqlite3.connect(db.db_path) as conn:
        conn.execute("DROP TRIGGER fail")
    [held] = await db.get_open_live_positions()
    result = await asyncio.gather(review(db, held, src), review(db, replace(held), deepcopy(src)))
    assert sorted(result) == ["closed", "stale"]
    assert len(read(db, "SELECT * FROM exit_fills")) == len(await db.get_all_trade_logs()) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"post_only": True},
        {"cancel_order_on_pause": True},
        {"price": "0.55"},
        {"no_price": 41},
        {"count": 8},
        {"order_id": "fiction/other"},
        {"error": {"reason": "private"}},
        {"side": "bid"},
        {"quote": "bad", "outcome_side": "yes"},
    ],
)
async def test_recovery_rejects_contradictory_wire_fields(tmp_path, change):
    db, held, src = await pending(tmp_path)
    src.order.update(change)
    await assert_held(db, held, src)


@pytest.mark.parametrize(
    "field,value",
    [
        ("taker_fees_dollars", "0.50"),
        ("maker_fees_dollars", "0.50"),
        ("average_fill_price", "0.60"),
        ("average_fee_paid", "0.70"),
    ],
)
async def test_an_earlier_terminal_snapshot_cannot_claim_different_amounts(tmp_path, field, value):
    db, held, src = await pending(tmp_path)
    src.pages["portfolio/orders"] = [[dict(src.order, **{field: value})]]
    await assert_held(db, held, src)


@pytest.mark.parametrize(
    "field,value", [("remaining", "6"), ("ioc", 1), ("starting_quantity", "11")]
)
async def test_damaged_local_basis_stays_on_hold(tmp_path, field, value):
    db, held, src = await pending(tmp_path, first=2)
    with sqlite3.connect(db.db_path) as conn:
        conn.execute(f"UPDATE exit_receipts SET {field}=?", (value,))
    src.pages["portfolio/fills"] = [
        [fill("original", 2, price="0.62", fee="0.0246"), fill("late", 8)]
    ]
    await assert_held(db, held, src)


async def test_no_credit_on_an_unfinished_sixth_page(tmp_path):
    db, held, src = await pending(tmp_path)
    src.pages["historical/fills"] = [[] for _ in range(6)]
    await assert_held(db, held, src)


@pytest.mark.parametrize(
    "conflict",
    [
        {"time_in_force": "good_till_canceled"},
        {"reduce_only": False},
        {"status": "resting", "remaining_count_fp": "1.00", "fill_count_fp": "9.00"},
    ],
)
async def test_saved_reduction_cannot_be_recovered_as_an_ordinary_order(tmp_path, conflict):
    db, held, src = await pending(tmp_path)
    src.order.update(conflict)
    if "status" in conflict:
        src.pages["portfolio/fills"] = [[fill("a", 9)]]
    await assert_held(db, held, src)


async def test_terminal_history_may_omit_create_flags_but_cannot_rewrite_them(tmp_path):
    db, held, src = await pending(tmp_path)
    del src.order["time_in_force"], src.order["reduce_only"]
    assert await review(db, held, src) == "closed"
    assert read(db)[0]["ioc"] == 1


@pytest.mark.parametrize("edit", ["delete", "replace", "role", "marker"])
async def test_changed_local_details_cannot_be_silently_restored_on_next_read(tmp_path, edit):
    db, held, src = await pending(tmp_path, legacy=True)
    first = fill("a", 3)
    src.pages["portfolio/fills"] = [[first]]
    src.order.update(status="resting", fill_count_fp="3.00", remaining_count_fp="7.00")
    assert await review(db, held, src) == "shrunk"
    assert read(db)[0]["fill_evidence"].startswith("v1:1:")
    [held] = await db.get_open_live_positions()
    with sqlite3.connect(db.db_path) as conn:
        conn.execute(
            {
                "delete": "DELETE FROM exit_fills",
                "replace": "UPDATE exit_fills SET fill_id='changed'",
                "role": "UPDATE exit_fills SET is_taker=1-is_taker",
                "marker": "UPDATE exit_receipts SET fill_evidence='unknown'",
            }[edit]
        )
    before = read(db, "SELECT * FROM exit_fills")
    src.order.update(status="executed", fill_count_fp="10.00", remaining_count_fp="0.00")
    src.pages["portfolio/fills"] = [[first, fill("b", 7)]]
    await assert_held(db, held, src)
    assert read(db, "SELECT * FROM exit_fills") == before


async def test_reordered_pages_have_one_stable_record_and_can_grow(tmp_path):
    db, held, src = await pending(tmp_path, legacy=True)
    first = fill("a", 2)
    second = fill("b", 1)
    src.pages["portfolio/fills"] = [[second], [first]]
    src.order.update(status="resting", fill_count_fp="3.00", remaining_count_fp="7.00")
    assert await review(db, held, src) == "shrunk"
    original = read(db)[0]["fill_evidence"]
    assert original.startswith("v1:2:")
    [held] = await db.get_open_live_positions()
    src.pages["portfolio/fills"] = [[first, second]]
    assert await review(db, held, src) == "unchanged"
    assert read(db)[0]["fill_evidence"] == original
    [held] = await db.get_open_live_positions()
    src.order.update(status="executed", fill_count_fp="10.00", remaining_count_fp="0.00")
    src.pages["portfolio/fills"] = [[fill("c", 7)], [first, second]]
    assert await review(db, held, src) == "closed"
    assert read(db)[0]["fill_evidence"].startswith("v1:3:")
    assert [s.quantity for s in await db.get_all_trade_logs()] == [3, 7]
