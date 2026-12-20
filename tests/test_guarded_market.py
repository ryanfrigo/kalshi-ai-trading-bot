"""Challenge guarded previews and confirmed calls with a recording fake only."""

from decimal import Decimal, localcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.agent.toolbelt import _limit_cents, close_position, place_guarded_order
from tests.market_fixtures import active_market

TICKER = "DEMO-ABC"


def fake(response, held="2.00"):
    client = AsyncMock()
    client.get_market.return_value = response
    client.get_balance.return_value = {"balance": 99999, "portfolio_value": 0}
    client._held_on_side.return_value = abs(Decimal(held))
    client.get_positions.return_value = {
        "cursor": "",
        "market_positions": [{"ticker": TICKER, "position_fp": held}]
    }
    client.get_orders.return_value = {"cursor": "", "orders": []}
    client.place_order.return_value = {"order_id": "fictional", "fill_count_fp": "1.00"}
    return client


async def request(client, tmp_path, action, *, dry=False, price=0.50, side="yes"):
    opts = dict(
        ticker=TICKER, count=1, dry=dry, price=price, journal_path=str(tmp_path / "decisions.jsonl")
    )
    if action == "sell":
        return await close_position(client, **opts)
    gov = AsyncMock()
    gov.check.return_value = SimpleNamespace(halted=False, current_equity_cents=99999)
    return await place_guarded_order(
        client, side=side, governor=gov, policy_path=str(tmp_path / "policy.json"), **opts
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize(
    "changes",
    [
        {"ticker": "WRONG"},
        {"ticker": None},
        {"market_ticker": "OTHER"},
        {"status": "closed"},
        {"status": "open"},
        {"status": "PRIVATE-TEXT"},
        {"market_type": "scalar"},
        {"result": "yes"},
        {"mve_collection_ticker": "COMBO"},
        {"notional_value_dollars": "10.00"},
        {"settlement_ts": "2025-01-02T00:00:00Z"},
        {"yes_ask_dollars": "0.50001"},
        {"yes_bid_dollars": "0.48000"},
        {"yes_bid_dollars": True},
        {"yes_bid_dollars": "NaN"},
        {"no_bid_dollars": None},
        {"yes_bid": 49},
        {"yes_ask": True},
        {"no_bid": "50"},
        {"no_ask": 53},
        {"no_ask_dollars": "0.5199"},
        {"yes_ask_dollars": "0.4000", "no_bid_dollars": "0.6000"},
        {"yes_bid_size_fp": "1.123"},
        {"no_bid_size_fp": "99.00"},
        {"yes_bid_size": 0},
        {"yes_ask_size_fp": None},
        {"yes_ask_size_fp": "-1"},
        {"quote_time": "2021-03-01T05:00:00Z"},
        {"quote_timestamp": "2099-01-01T00:00:00Z"},
        {"open_time": "2098-01-01T00:00:00Z"},
        {"close_time": "2020-01-01T00:00:00Z"},
        {"latest_expiration_time": None},
        {"close_time": "2028-01-01T00:00:00"},
    ],
)
async def test_unusable_market_refuses_even_an_explicit_price(action, changes, tmp_path):
    client = fake({"market": active_market(**changes)})
    result = await request(client, tmp_path, action)
    assert result["ok"] is False and "market_not_tradeable" in result["reason"]
    assert "PRIVATE-TEXT" not in str(result)
    client.place_order.assert_not_awaited()
    assert not (tmp_path / "decisions.jsonl").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize(
    "envelope",
    [
        None,
        [],
        {"market": None},
        {"market": {}},
        {"market": active_market(), "ticker": "OTHER"},
        {"market": active_market(), "market_ticker": "OTHER"},
        {"market": active_market(), "error": {}},
    ],
)
async def test_refuses_invalid_envelopes(action, envelope, tmp_path):
    client = fake(envelope)
    assert not (await request(client, tmp_path, action, dry=True))["ok"]
    client.place_order.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action,side,field",
    [
        ("buy", "yes", "yes_ask_size_fp"),
        ("buy", "no", "yes_bid_size_fp"),
        ("sell", "yes", "yes_bid_size_fp"),
        ("sell", "no", "yes_ask_size_fp"),
    ],
)
async def test_zero_selected_size_refuses_an_explicit_limit(action, side, field, tmp_path):
    client = fake({"market": active_market(**{field: "0.00"})}, "-2" if side == "no" else "2")
    assert not (await request(client, tmp_path, action, side=side))["ok"]
    client.place_order.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action,side,cents",
    [
        ("buy", "yes", 50),
        ("buy", "no", 52),
        ("sell", "yes", 48),
        ("sell", "no", 50),
    ],
)
async def test_whole_cent_implicit_limits_use_the_requested_side(action, side, cents, tmp_path):
    row = active_market(yes_bid=48, yes_ask=50, no_bid=50, no_ask=52)
    client = fake({"market": row}, "-2" if side == "no" else "2")
    result = await request(client, tmp_path, action, side=side, price=None, dry=True)
    assert result["ok"] and result["price_cents"] == cents
    client.place_order.assert_not_awaited()


def test_a_host_decimal_context_cannot_change_limit_prices():
    with localcontext() as context:
        context.prec = 1
        assert _limit_cents(Decimal("0.995")) is None
        assert _limit_cents(Decimal("0.9949")) is None
        assert _limit_cents(Decimal("0.55001")) is None
        assert _limit_cents(Decimal("0.55000")) == 55
        assert _limit_cents(0.99) == 99


@pytest.mark.asyncio
@pytest.mark.parametrize("during", ["quote", "exposure"])
async def test_slow_market_or_portfolio_checks_block_dispatch(monkeypatch, tmp_path, during):
    from kalshi_toolbox.utils import market_quote

    tick = 100.0
    monkeypatch.setattr(market_quote, "time", SimpleNamespace(monotonic=lambda: tick))
    row = active_market()
    client = fake({"market": row})

    async def slow(*args, **kwargs):
        nonlocal tick
        tick += market_quote.FRESH_SECONDS + 1
        return {"market": row} if during == "quote" else {"cursor": "", "orders": []}

    if during == "quote":
        client.get_market.side_effect = slow
    else:
        client.get_orders.side_effect = slow
    result = await request(client, tmp_path, "buy")
    assert not result["ok"] and result["reason"] == "market_not_tradeable"
    client.place_order.assert_not_awaited()


def test_low_host_precision_cannot_hide_a_conflicting_price():
    from kalshi_toolbox.utils.market_quote import active_quote

    with localcontext() as context:
        context.prec = 1
        assert active_quote(active_market(), TICKER).yes_bid == Decimal("0.48")
        with pytest.raises(ValueError):
            active_quote(active_market(no_ask_dollars="0.5201"), TICKER)
        with pytest.raises(ValueError):
            active_quote(active_market(yes_bid=50), TICKER)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["buy", "sell"])
async def test_expired_during_journal_lock_never_reaches_client(action, monkeypatch, tmp_path):
    from kalshi_toolbox.agent.submissions import SubmissionJournal
    from kalshi_toolbox.clients.kalshi_client import KalshiOrderBlocked
    from kalshi_toolbox.utils import market_quote

    tick = 0.0
    monkeypatch.setattr(market_quote, "time", SimpleNamespace(monotonic=lambda: tick))
    original = SubmissionJournal.reserve

    def reserve(*args, **kwargs):
        nonlocal tick
        original(*args, **kwargs)
        tick += market_quote.FRESH_SECONDS + 1

    monkeypatch.setattr(SubmissionJournal, "reserve", reserve)
    client = fake({"market": active_market()})
    with pytest.raises(KalshiOrderBlocked, match="MARKET_STALE"):
        await request(client, tmp_path, action)
    client.place_order.assert_not_awaited()
    rows = SubmissionJournal.snapshot(str(tmp_path / "decisions.jsonl")).before
    assert len(rows) == 1 and rows[0]["status"] == "rejected"
    assert "guarded_quote" not in rows[0] and "quoted_at" not in rows[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["buy", "sell"])
async def test_simulation_route_cannot_mislabel_an_actual_client(action, tmp_path):
    client = fake({"market": active_market()})
    args = dict(
        ticker=TICKER,
        count=1,
        dry=False,
        price=0.48,
        submission_route="simulation",
        journal_path=str(tmp_path / "journal.jsonl"),
    )
    if action == "buy":
        gov = AsyncMock()
        gov.check.return_value = SimpleNamespace(halted=False, current_equity_cents=99999)
        result = await place_guarded_order(
            client, side="yes", governor=gov, policy_path=str(tmp_path / "policy.json"), **args
        )
        gov.check.assert_not_awaited()
    else:
        result = await close_position(client, **args)
    assert result == {"ok": False, "reason": "invalid submission route"}
    client.get_market.assert_not_awaited()
    client.get_positions.assert_not_awaited()
    client.place_order.assert_not_awaited()
