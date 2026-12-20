"""An unfiltered portfolio read needs coherent event and market evidence."""

from decimal import localcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.agent.status import portfolio_status
from kalshi_toolbox.utils.balances import checked_portfolio_cents
from kalshi_toolbox.utils.pagination import PaginationError


def reply(key="A", **changes):
    return {
        "market_positions": [
            {"ticker": key + "-1", "position_fp": "-1.25", "market_exposure_dollars": "0.0321"},
        ],
        "event_positions": [
            {
                "event_ticker": key,
                "event_exposure_dollars": "0.0321",
                "fees_paid_dollars": "0.000013",
                "realized_pnl_dollars": "-0.100003",
                "total_cost_dollars": "0.1409",
                "total_cost_shares_fp": "3.50",
            }
        ],
        "cursor": "",
        **changes,
    }


def account(*pages, mark="1.02"):
    return SimpleNamespace(
        get_balance=AsyncMock(
            return_value={"balance_dollars": "8.1249", "portfolio_value_dollars": mark}
        ),
        get_positions=AsyncMock(side_effect=pages),
    )


@pytest.fixture(params=[checked_portfolio_cents, portfolio_status])
def read(request):
    return request.param


@pytest.mark.parametrize(
    "kind,bad",
    [
        ("page", {"exchange_index": 2}),
        ("page", {"subaccount": False}),
        ("page", {"event_positions": None}),
        ("page", {"market_positions": [None]}),
        ("page", {"market_positions": []}),
        ("page", {"event_positions": []}),
        ("page", {"event_positions": [None]}),
        ("market", {"exchange_index": 1}),
        ("market", {"subaccount_number": 3}),
        ("market", {"ticker": "A-1"}),
        ("market", {"ticker": "PRIVATE RECORD"}),
        ("market", {"market_ticker": "A-1"}),
        ("market", {"position": 1}),
        ("market", {"position_fp": "-0.001"}),
        ("market", {"position_fp": "0"}),
        ("market", {"position_fp": True}),
        ("market", {"market_exposure_dollars": "PRIVATE RECORD"}),
        ("market", {"market_exposure_dollars": "1.250001"}),
        ("market", {"market_exposure": 8}),
        ("event", {"event_ticker": "A"}),
        ("event", {"event_ticker": "PRIVATE RECORD"}),
        ("event", {"subaccount": 1}),
        ("event", {"exchange_index": False}),
        ("event", {"event_exposure": 21}),
        ("event", {"event_exposure_dollars": "-1"}),
    ],
)
async def test_later_page_cannot_hide_malformed_or_repeated_rows(read, kind, bad):
    second = reply("B")
    target = second if kind == "page" else second[kind + "_positions"][0]
    target.update(bad)
    client = account(reply(cursor="next"), second)
    with pytest.raises((ValueError, PaginationError)) as caught:
        await read(client)
    assert "PRIVATE" not in str(caught.value)
    client.get_balance.assert_awaited_once_with()
    assert client.get_positions.await_count == 2
    assert client.get_positions.await_args.kwargs["cursor"] == "next"


@pytest.mark.parametrize("mark", ["0.000001", "0.0099", "10.00"])
async def test_any_mark_without_open_markets_is_unexplained(read, mark):
    flat = reply(market_positions=[], event_positions=[])
    with pytest.raises(ValueError):
        await read(account(flat, mark=mark))


async def test_an_event_on_another_page_cannot_stand_in_for_missing_market_rows(read):
    client = account(reply(event_positions=[], cursor="next"), reply("B"))
    with pytest.raises(ValueError):
        await read(client)
    assert client.get_positions.await_count == 1


async def test_no_guessing_a_market_from_an_event_or_an_event_from_a_market(read):
    page = reply()
    page["event_positions"].extend(reply("B")["event_positions"])
    with pytest.raises(ValueError):
        await read(account(page))


async def test_later_omission_is_not_a_legacy_single_page(read):
    client = account(reply(cursor="next"), {"cursor": "", "market_positions": []})
    with pytest.raises((ValueError, PaginationError)):
        await read(client)


async def test_confirmation_keeps_full_precision_and_does_not_use_cost_as_a_mark(read):
    first, last = reply(cursor="next"), reply("B")
    first["market_positions"].append({"ticker": "A-2", "position_fp": "0.02"})
    last["event_positions"][0]["event_exposure_dollars"] = "0"
    last["market_positions"][0]["market_exposure_dollars"] = "0"
    client = account(first, last)
    with localcontext() as ctx:
        ctx.prec = 2
        result = await read(client)
    client.get_balance.assert_awaited_once_with()
    assert client.get_positions.await_count == 2
    if read is checked_portfolio_cents:
        assert result == (812, 102)
    else:
        assert result["open_market_count"] == 3 and result["equity"] == 9.14
        assert len(result["active_positions"]) == 1


async def test_cash_only_adapter_without_event_totals_can_supply_an_explicit_empty_book():
    client = account({"cursor": "", "market_positions": []}, mark="0")
    assert await checked_portfolio_cents(client) == (812, 0)


async def test_market_only_page_cannot_hide_a_nonempty_event_book(read):
    page = reply()
    del page["event_positions"]
    with pytest.raises((ValueError, PaginationError)):
        await read(account(page))


@pytest.mark.parametrize("key", ["market_positions", "event_positions"])
async def test_repeated_rows_on_one_page_are_ambiguous_even_if_they_are_equal(read, key):
    page = reply()
    page[key] += [dict(page[key][0])]
    with pytest.raises(ValueError):
        await read(account(page))


async def test_page_storage_reused_by_an_adapter_cannot_rewrite_an_earlier_result():
    first = reply(cursor="next")
    second = reply("B")

    async def pages(cursor=None, **_):
        if cursor is None:
            return first
        first["event_positions"][0].update(second["event_positions"][0])
        return second

    client = account()
    client.get_positions = pages
    result = await portfolio_status(client)
    assert [r["event"] for r in result["active_positions"]] == ["A", "B"]


async def test_a_well_formed_empty_book_does_not_need_an_invented_position_for_flat_history(read):
    page = reply()
    page["market_positions"][0].update(position_fp="0", market_exposure_dollars="0")
    page["event_positions"][0]["event_exposure_dollars"] = "0"
    result = await read(account(page, mark="0"))
    if read is checked_portfolio_cents:
        assert result == (812, 0)
    else:
        assert result["open_market_count"] == 0 and result["active_positions"] == []
