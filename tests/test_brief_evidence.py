"""Fixtures for a private, read-only account preview. No account or network."""

import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.agent.toolbelt import account_brief
from kalshi_toolbox.risk.risk_governor import RiskGovernor

NOW = datetime(2026, 12, 1, 4, tzinfo=timezone.utc)


@pytest.fixture
def observe(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    guard = RiskGovernor(clock=lambda: NOW, max_daily_loss_pct=5, max_drawdown_pct=15)
    guard.save_state(
        dict(date=NOW.date().isoformat(), sod_equity_cents=1000, peak_equity_cents=1000)
    )
    before = guard.state_path.read_bytes(), guard.state_path.stat().st_mtime_ns

    async def run(*pages, mark="0.00", cash=1000, orders=()):
        client = AsyncMock()
        client.get_positions.side_effect = list(pages)
        client.get_balance.return_value = {"balance": cash, "portfolio_value_dollars": mark}
        client.get_orders.return_value = {"cursor": "", "orders": list(orders)}
        result = await account_brief(client, guard)
        client.get_balance.assert_awaited_once_with()
        assert client.get_positions.await_count == len(pages)
        client.get_orders.assert_awaited_once()
        assert client.get_orders.call_args.kwargs["status"] == "resting"
        assert before == (guard.state_path.read_bytes(), guard.state_path.stat().st_mtime_ns)
        assert guard.dispatch_state is None
        assert result["governor"]["preview"]
        assert "PRIVATE TEXT" not in json.dumps(result, allow_nan=False)
        return result

    return run


def position(**changes):
    return {
        "ticker": "EXAMPLE-1",
        "position_fp": "-0.75",
        "total_traded_dollars": "9.123456",
        "market_exposure_dollars": "0.012345",
        **changes,
    }


def event(**changes):
    return {"event_ticker": "EXAMPLE", "event_exposure_dollars": "0.012345", **changes}


def page(*markets, **changes):
    return {"market_positions": list(markets), "cursor": "", **changes}


def incomplete(result):
    assert result["read_errors"]
    assert result["governor"]["halted"]
    assert "SNAPSHOT_INCOMPLETE" in result["governor"]["reasons"]


@pytest.mark.parametrize("mark", ["0.000001", "0.01", "1.00"])
async def test_flat_inventory_cannot_explain_a_positive_mark(observe, mark):
    result = await observe(page(cursor="next"), page(), mark=mark)
    incomplete(result)
    assert result["positions"] == []
    assert "positions: unexplained portfolio value" in result["read_errors"]


@pytest.mark.parametrize("mark", ["0", "0.000001", "0.01"])
async def test_count_the_last_page_and_preserve_fractional_quantities(observe, mark):
    result = await observe(
        page(cursor="next", event_positions=[]),
        page(position(), event_positions=[event()]),
        mark=mark,
    )
    assert not result["read_errors"] and not result["governor"]["halted"]
    assert result["positions"] == [
        {
            "ticker": "EXAMPLE-1",
            "side": "NO",
            "count": 0.75,
            "traded": 9.123456,
            "exposure": 0.012345,
        }
    ]


@pytest.mark.parametrize(
    "changes",
    [
        {"market_exposure_dollars": "0.750001"},
        {"market_exposure": 2},
        {"market_exposure_dollars": 0.01},
        {"market_exposure_dollars": 0},
        {"market_exposure_dollars": True},
        {"market_exposure_dollars": "-1"},
        {"market_exposure_dollars": "0.1234567"},
        {"market_exposure_dollars": "PRIVATE TEXT"},
    ],
)
async def test_invalid_or_unrepresentable_cost_is_withheld_without_losing_quantity(
    observe, changes
):
    result = await observe(page(position(**changes)))
    incomplete(result)
    assert result["positions"][0]["count"] == 0.75 and result["positions"][0]["exposure"] is None


@pytest.mark.parametrize(
    "value", [10, True, 0.1, "1e2", "-0.25", "PRIVATE TEXT", "99999999999999999.123456"]
)
async def test_undisplayable_turnover_stays_unknown(observe, value):
    result = await observe(page(position(total_traded_dollars=value)))
    incomplete(result)
    assert result["positions"][0]["traded"] is None


@pytest.mark.parametrize(
    "ticker", ["PRIVATE TEXT", "../OTHER", "ORD#X", "\u202eX", "?AD", "A" * 129, ""]
)
async def test_untrusted_position_identifiers_never_become_display_labels(observe, ticker):
    result = await observe(page(position(ticker=ticker), position()))
    incomplete(result)
    assert [row["ticker"] for row in result["positions"]] == ["EXAMPLE-1"]


@pytest.mark.parametrize("cost", ["0", "0.000001", None, 0])
async def test_a_closed_market_can_have_past_volume_but_no_open_basis(observe, cost):
    result = await observe(page(position(position_fp="0.00", market_exposure_dollars=cost)))
    assert result["positions"] == []
    if cost == "0":
        assert not result["read_errors"]
    else:
        incomplete(result)


@pytest.mark.parametrize(
    "rows",
    [
        None,
        [],
        {},
        [None],
        [event(exchange_index=1)],
        [event(event_ticker="PRIVATE TEXT")],
        [event(), event()],
        [event(), event(event_ticker="OTHER")],
        [event(event_exposure=7)],
    ],
)
async def test_inconsistent_optional_event_totals_require_review(observe, rows):
    result = await observe(page(position(), event_positions=rows))
    incomplete(result)
    assert len(result["positions"]) == 1


@pytest.mark.parametrize("last", [{}, {"event_positions": [event()]}])
async def test_do_not_lose_or_repeat_event_totals_across_pages(observe, last):
    result = await observe(
        page(position(), event_positions=[event()], cursor="B"),
        page(position(ticker="EXAMPLE-2"), **last),
    )
    incomplete(result)
    assert len(result["positions"]) == 2


async def test_turnover_is_not_a_mark_and_does_not_prove_ownership(observe):
    result = await observe(page(position(position_fp="0", market_exposure_dollars="0.0")))
    assert (
        not result["read_errors"] and result["positions"] == [] and not result["governor"]["halted"]
    )


async def test_a_malformed_resting_read_cannot_leave_an_all_clear_preview(observe):
    result = await observe(page(), orders=[None])
    incomplete(result)


async def test_incomplete_preview_never_erases_an_existing_loss_warning(observe):
    result = await observe(page(), cash=700, mark="0.01")
    incomplete(result)
    assert result["governor"]["reasons"] == ["DAILY_LOSS", "DRAWDOWN", "SNAPSHOT_INCOMPLETE"]


async def test_a_malformed_quantity_stays_unknown_even_if_a_legacy_count_is_present(observe):
    item = position(position=-1)
    del item["position_fp"]
    result = await observe(page(item))
    incomplete(result)
    assert not result["positions"]


async def test_do_not_round_a_large_fractional_holding_to_another_quantity(observe):
    result = await observe(page(position(position_fp="12345678901234567.89")))
    incomplete(result)
    assert not result["positions"]


async def test_do_not_display_the_risk_fallback_as_the_holding_cost(observe):
    item = position()
    del item["market_exposure_dollars"]
    result = await observe(page(item))
    incomplete(result)
    assert result["positions"][0]["exposure"] is None


def order(**changes):
    return {
        "ticker": "EXAMPLE-1",
        "order_id": "sample-1",
        "status": "resting",
        "outcome_side": "no",
        "book_side": "ask",
        "no_price_dollars": "0.5315",
        "yes_price_dollars": "0.4685",
        "remaining_count_fp": "0.55",
        "initial_count_fp": "1.00",
        "fill_count_fp": "0.45",
        **changes,
    }


async def test_only_an_allowlisted_view_of_valid_resting_terms_is_returned(observe):
    row = order(memo="PRIVATE TEXT", action="buy", side="yes", client_order_id="PRIVATE TEXT")
    result = await observe(page(), orders=[row])
    assert not result["read_errors"]
    assert result["resting_orders"] == [
        {
            "ticker": "EXAMPLE-1",
            "order_id": "sample-1",
            "outcome_side": "no",
            "no_price": "0.5315",
            "remaining": "0.55",
        }
    ]


@pytest.mark.parametrize(
    "partial",
    [
        {"book_side": "ask"},
        {"outcome_side": "no"},
        {"action": "sell", "side": "yes"},
    ],
)
async def test_canonical_and_legacy_order_directions_can_be_displayed(observe, partial):
    row = order()
    del row["outcome_side"], row["book_side"]
    result = await observe(page(), orders=[row | partial])
    assert not result["read_errors"] and result["resting_orders"][0]["outcome_side"] == "no"


@pytest.mark.parametrize(
    "changes",
    [
        {"no_price_dollars": "PRIVATE TEXT"},
        {"yes_price_dollars": "0.11"},
        {"no_price_dollars": None},
        {"no_price_dollars": True},
        {"no_price_dollars": 0.5315},
        {"no_price_dollars": "1.00"},
        {"no_price_dollars": "0.00"},
        {"no_price_dollars": "0.5315001"},
        {"no_price": 53},
        {"yes_price": 47},
        {"no_price": False},
        {"yes_price_dollars": []},
    ],
)
async def test_bad_quote_cannot_be_forwarded_as_a_real_limit(observe, changes):
    result = await observe(page(), orders=[order(**changes)])
    incomplete(result)
    row = result["resting_orders"][0]
    assert row["no_price"] is None and row["remaining"] == "0.55"


@pytest.mark.parametrize(
    "bad",
    [
        {"order_id": "../PRIVATE"},
        {"order_id": "a b"},
        {"order_id": "x" * 129},
        {"order_id": "a\n"},
        {"order_id": "coid:bogus"},
        {"order_id": "PRIVATE TEXT"},
        {"ticker": "PRIVATE TEXT"},
        {"ticker": "A\u202e"},
        {"ticker": "B/.."},
        {"ticker": "X" * 129},
        {"market_ticker": "OTHER"},
        {"subaccount": 2},
        {"subaccount_number": 1},
        {"exchange_index": 2},
    ],
)
async def test_unverified_identity_or_scope_does_not_mask_a_later_valid_order(observe, bad):
    result = await observe(page(), orders=[order(**bad), order(order_id="sample-2")])
    incomplete(result)
    assert [row["order_id"] for row in result["resting_orders"]] == ["sample-2"]


@pytest.mark.parametrize(
    "bad",
    [
        {"outcome_side": "PRIVATE TEXT"},
        {"book_side": []},
        {"book_side": "bid"},
        {"status": "canceled"},
        {"remaining_count_fp": 0.55},
        {"remaining_count_fp": "0.0001"},
        {"remaining_count_fp": "0"},
        {"remaining_count_fp": "-1"},
        {"remaining_count": 1},
        {"fill_count_fp": "0.46"},
        {"initial_count_fp": "0.50"},
        {"initial_count": False},
    ],
)
async def test_unverified_terms_cannot_reach_a_client_or_break_the_rest_of_the_page(observe, bad):
    result = await observe(page(), orders=[order(**bad), order(order_id="sample-2")])
    incomplete(result)
    first, second = result["resting_orders"]
    assert first["order_id"] == "sample-1" and first["ticker"] == "EXAMPLE-1"
    assert first["remaining"] is first["no_price"] is first["outcome_side"] is None
    assert second["remaining"] == "0.55" and second["outcome_side"] == "no"


@pytest.mark.parametrize("changes,seen", [({}, None), ({"no_price": 53}, "0.53")])
async def test_a_missing_price_stays_unknown_and_exact_legacy_cents_can_be_read(
    observe, changes, seen
):
    row = order(yes_price_dollars="0.4700", **changes)
    del row["no_price_dollars"]
    result = await observe(page(), orders=[row])
    assert not result["read_errors"]
    assert result["resting_orders"][0]["no_price"] == seen
