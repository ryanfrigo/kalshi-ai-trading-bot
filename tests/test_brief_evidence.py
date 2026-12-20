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
