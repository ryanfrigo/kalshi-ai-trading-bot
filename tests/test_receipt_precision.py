"""Receipts must agree down to the last fractional fill at any caller precision."""

from decimal import Context, Decimal, Inexact, localcontext

import pytest

from kalshi_toolbox.agent.order_terms import verify_saved_terms
from kalshi_toolbox.agent.settle import settlement_pnl, summarize_settlements
from kalshi_toolbox.clients.kalshi_client import build_order_v2_payload
from kalshi_toolbox.utils.direct_receipts import verify_acknowledgement
from kalshi_toolbox.utils.entry_receipts import entry_receipt
from kalshi_toolbox.utils.exit_receipts import direct_exit
from kalshi_toolbox.utils.order_evidence import side_limit, terminal_snapshot, verify_quantity
from tests.test_direct_receipts import reply, terms
from tests.test_exit_intents import read
from tests.test_exit_recovery import fill, pending, review
from tests.test_terminal_fills import decision, order, part, reconcile


def test_a_hundredth_of_a_contract_cannot_disappear_when_checking_a_reply():
    sent = build_order_v2_payload(**terms())
    excess = reply(fill_count="5.00", remaining_count="0.01")
    resting = dict(
        status="resting", fill_count_fp="4.91", remaining_count_fp="0.10", initial_count_fp="5.00"
    )
    with localcontext(Context()) as ctx:
        ctx.prec = 1
        with pytest.raises(ValueError):
            verify_acknowledgement(excess, sent)
        with pytest.raises(ValueError):
            verify_quantity(resting, Decimal("5.00"), allow_resting=True)
        with pytest.raises(ValueError):
            side_limit({"yes_price_dollars": "0.6000", "no_price_dollars": "0.4001"}, "yes")
        assert not ctx.flags[Inexact]


def test_no_side_average_fill_price_fees_and_proceeds_use_all_decimal_places():
    buy = build_order_v2_payload(**terms("no", "buy", "market"))
    sell = build_order_v2_payload(**terms("no", "sell"))
    partial = reply(average_fill_price="0.365432", remaining_count="0.00")
    sale = reply(average_fill_price="0.353211", average_fee_paid="0.012345")
    with localcontext(Context()) as ctx:
        ctx.prec = 1
        ctx.traps[Inexact] = True
        entry = entry_receipt(partial, submitted=buy)
        assert entry.state == "partial" and entry.average_price == "0.634568"
        exit = direct_exit(sale, sell)
        assert exit.proceeds == Decimal("0.80848625")
        assert exit.fees == Decimal("0.01543125")
        assert exit.remaining == Decimal("3.75")


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["YES", "NO"])
async def test_a_restart_reconciles_exact_partial_sales_without_rounding_ledger_rows(
    tmp_path, side
):
    db, held, source = await pending(tmp_path, side=side, cap=7)
    left = fill("left", "3.00", price="0.6000", fee="0.012345", side=side)
    right = fill("right", "4.00", price="0.6100", fee="0.006789", side=side)
    source.pages["portfolio/fills"] = [[left, right]]
    with localcontext(Context()) as ctx:
        ctx.prec = 1
        ctx.traps[Inexact] = True
        assert await review(db, held, source) == "shrunk"
        [receipt] = read(db)
        assert Decimal(receipt["proceeds"]) == Decimal("4.24")
        assert Decimal(receipt["fees"]) == Decimal("0.019134")
        [position] = await db.get_open_live_positions()
        assert position.quantity == 3
        [sale] = await db.get_all_trade_logs()
        assert sale.quantity == 7 and sale.exit_price == pytest.approx(4.24 / 7)
        assert sale.pnl == pytest.approx(1.44)
        assert not ctx.flags[Inexact]
    assert all(method == "GET" for method, _, _ in source.requests)
    assert await review(db, held, source) == "stale"
    assert len(await db.get_all_trade_logs()) == 1


def test_canonical_receipt_does_not_round_evidence_to_the_callers_precision():
    evidence = order(taker_fill_cost_dollars="0.982560", maker_fees_dollars="0.012001")
    with localcontext(Context()) as ctx:
        ctx.prec = 1
        snapshot = terminal_snapshot(evidence)
        assert snapshot["fill_count_fp"] == "2.5"
        assert snapshot["taker_fill_cost_dollars"] == "0.98256"
        assert snapshot["maker_fees_dollars"] == "0.012001"
        assert not ctx.flags[Inexact]


@pytest.mark.parametrize("side,book", [("yes", "bid"), ("no", "ask")])
def test_terminal_cost_with_a_repeating_average_is_checked_before_display(side, book):
    record = decision(side=side, order_type="limit")
    receipt = order(
        fill_count_fp="3.00",
        book_side=book,
        time_in_force="good_till_canceled",
        yes_price_dollars="0.4000" if side == "yes" else "0.6000",
        no_price_dollars="0.6000" if side == "yes" else "0.4000",
        taker_fill_cost_dollars="0.99001",
        maker_fill_cost_dollars="0.10999",
    )
    first = part(outcome_side=side, count_fp="1.61")
    second = part(outcome_side=side, count_fp="1.39", fill_id="part-2")
    with localcontext(Context()) as ctx:
        ctx.prec = 1
        ctx.traps[Inexact] = True
        (saved,), changes = reconcile([record], [receipt], [first, second, second])
        assert len(changes) == 1 and saved["count"] == 3
        assert saved["price"] == 11 / 30
        assert saved["terminal_receipt"]["maker_fill_cost_dollars"] == "0.10999"
        verify_saved_terms(saved)
        assert reconcile([saved], [receipt], [first, second]) == ([saved], [])
        short = dict(second, count_fp="1.38")
        assert reconcile([record], [receipt], [first, short]) == ([record], [])
        dear = dict(receipt, maker_fill_cost_dollars="0.209991")
        assert reconcile([record], [dear], [first, second]) == ([record], [])
        assert not ctx.flags[Inexact]
    verify_saved_terms(saved)


def test_fractional_settlement_can_be_a_small_loss_even_when_the_side_won():
    example = dict(
        yes_count_fp="1.23",
        no_count_fp="0",
        market_result="yes",
        yes_total_cost_dollars="1.219987",
        no_total_cost_dollars="0",
        fee_cost="0.010014",
        revenue=123,
    )
    with localcontext(Context()) as ctx:
        ctx.prec = 1
        ctx.traps[Inexact] = True
        result = settlement_pnl(example)
        assert result == settlement_pnl(dict(example, revenue_dollars="1.23"))
        assert result["won"] and result["pnl"] == -0.000001
        other = settlement_pnl(dict(example, fee_cost="0.000001"))
        total = summarize_settlements([result, other])
        assert total["pnl"] == total["by_side"]["yes"]["pnl"] == 0.010011
        assert not ctx.flags[Inexact]
