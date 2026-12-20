"""Old ID-only exit records need actual executions, even after a price improvement."""
from datetime import datetime, timedelta, timezone
from decimal import Context, Inexact, localcontext

import pytest

from kalshi_toolbox.jobs.execute import reconcile_resting_exit
from kalshi_toolbox.utils.database import DatabaseManager, Position
from tests.test_exit_recovery import History, fill

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


async def scenario(tmp_path, side="YES", prior=2):
    db = DatabaseManager(str(tmp_path / "old.db"))
    await db.initialize()
    pos = Position("FICTION", side, 0.40, 10 - prior, START, rationale="private", live=True)
    pos.id = await db.add_position(pos)
    await db.set_exit_order(pos.id, "fiction-order", float(prior))
    [position] = await db.get_open_live_positions()
    order = dict(
        order_id="fiction-order",
        ticker="FICTION",
        client_order_id="original",
        book_side="ask" if side == "YES" else "bid",
        status="resting",
        created_time=START.isoformat(),
        yes_price_dollars="0.60" if side == "YES" else "0.40",
        no_price_dollars="0.40" if side == "YES" else "0.60",
        initial_count_fp="10.00",
        fill_count_fp="6.00",
        remaining_count_fp="4.00",
        taker_fees_dollars="0.06",
        maker_fees_dollars="0",
    )
    a, b, c = [
        fill(ident, qty, price=price, at=START + timedelta(seconds=i), side=side)
        for i, (ident, qty, price) in enumerate(
            [("a", 2, "0.61"), ("b", 3, "0.71"), ("c", 1, "0.66")], 1
        )
    ]
    src = History(order, [c, b])
    unrelated = dict(a, order_id="other", fill_id="other", trade_id="other")
    src.pages["historical/fills"] = [[unrelated, b], [a]]
    return db, position, src


@pytest.mark.parametrize("side", ["YES", "NO"])
@pytest.mark.parametrize("prior,quantity,proceeds", [(2, 4, 2.79), (0, 6, 4.01)])
async def test_only_price_of_new_executions_counts_once(tmp_path, side, prior, quantity, proceeds):
    db, position, src = await scenario(tmp_path, side, prior)
    with localcontext(Context(prec=1)) as context:
        context.traps[Inexact] = True
        assert await reconcile_resting_exit(position, src, db) == "shrunk"
        assert not context.flags[Inexact]
    [held] = await db.get_open_live_positions()
    assert held.quantity == 4 and held.exit_order_filled == 6
    assert src.detail_count == 2 and len(src.requests) == 3
    assert all(method == "GET" for method, _, _ in src.requests)
    assert await reconcile_resting_exit(held, src, db) == "unchanged"
    [entry] = await db.get_all_trade_logs()
    assert entry.quantity == quantity and entry.exit_price == pytest.approx(proceeds / quantity)
    assert entry.pnl == pytest.approx(proceeds - quantity * 0.40)
    assert entry.strategy is None and "private" not in entry.rationale


@pytest.mark.parametrize(
    "issue",
    [
        "no archive",
        "missing first",
        "duplicate mismatch",
        "legacy name on another order",
        "prior boundary",
        "cut fill",
        "fill before order",
        "future",
        "aliased",
        "changed",
        "wrong fee",
        "wrong account",
        "missing request",
        "invalid initial",
        "expired",
        "below limit",
        "remaining",
        "wrong average",
        "missing creation time",
        "same second",
    ],
)
async def test_unproved_legacy_increment_stays_on_hold(tmp_path, issue):
    db, position, src = await scenario(tmp_path, prior=1 if issue == "cut fill" else 2)
    a = src.pages["historical/fills"][1][0]
    c, b = src.pages["portfolio/fills"][0]
    if issue == "no archive":
        src.pages["historical/fills"] = [TimeoutError()]
    elif issue == "missing first":
        src.pages["historical/fills"][1] = []
    elif issue == "duplicate mismatch":
        src.pages["historical/fills"][0][1] = dict(b, fee_cost="0.01")
    elif issue == "legacy name on another order":
        src.pages["historical/fills"][0][0]["trade_id"] = a["fill_id"]
    elif issue == "prior boundary":
        a["created_time"] = b["created_time"]
    elif issue == "fill before order":
        a["created_time"] = (START - timedelta(microseconds=1)).isoformat()
    elif issue == "future":
        a["created_time"] = "2099-01-01T00:00:00Z"
    elif issue == "aliased":
        src.order["fill_count"] = 5
    elif issue == "changed":
        src.after = dict(src.order, status="canceled", remaining_count_fp="0")
    elif issue == "wrong fee":
        src.order["taker_fees_dollars"] = "0.07"
    elif issue == "wrong account":
        c["subaccount_number"] = 1
    elif issue == "missing request":
        src.order.pop("client_order_id")
    elif issue == "invalid initial":
        src.order["initial_count_fp"] = "11.00"
    elif issue == "expired":
        src.order["expiration_time"] = "2030-01-01T00:00:00Z"
    elif issue == "below limit":
        c.update(yes_price_dollars="0.59", no_price_dollars="0.41")
    elif issue == "remaining":
        src.order["remaining_count_fp"] = "3"
    elif issue == "wrong average":
        src.order["average_fill_price"] = "0.60"
    elif issue == "missing creation time":
        src.order.pop("created_time")
    elif issue == "same second":
        src.order["created_time"] = (START + timedelta(seconds=1, microseconds=1)).isoformat()
    assert await reconcile_resting_exit(position, src, db) == "unchanged"
    [held] = await db.get_open_live_positions()
    assert held.exit_order_read_failures == 1 and held.quantity == position.quantity
    assert (
        held.exit_order_id == position.exit_order_id
        and held.exit_order_filled == position.exit_order_filled
    )
    assert not await db.get_all_trade_logs()


@pytest.mark.parametrize("archive", ["empty", "contradiction", "incomplete"])
async def test_zero_terminal_sale_must_agree_with_both_fill_sources(tmp_path, archive):
    db, position, src = await scenario(tmp_path, prior=0)
    src.order.update(
        status="canceled", fill_count_fp="0", remaining_count_fp="0", taker_fees_dollars="0"
    )
    src.pages["portfolio/fills"] = [[]]
    if archive == "empty":
        src.pages["historical/fills"] = [[]]
    elif archive == "incomplete":
        src.pages["historical/fills"] = [[], TimeoutError()]
    result = await reconcile_resting_exit(position, src, db)
    [held] = await db.get_open_live_positions()
    assert held.quantity == 10 and not await db.get_all_trade_logs()
    if archive == "empty":
        assert result == "cleared" and held.exit_order_id is None
    else:
        assert result == "unchanged" and held.exit_order_id == "fiction-order"
        assert held.exit_order_read_failures == 1
