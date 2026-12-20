"""Exercise example entry points against a private in-memory account and book."""

import asyncio
from importlib import import_module
import sys
from unittest.mock import AsyncMock, Mock

import pytest

bot = import_module("examples.06_custom_bot")
single = import_module("examples.03_guarded_order")


def snapshot():
    return {"orderbook_fp": {"yes_dollars": [["0.5200", "3.90"]],
                             "no_dollars": [["0.4600", "2.75"]]}}


@pytest.fixture
def account(monkeypatch):
    client = Mock(get_orderbook=AsyncMock(return_value=snapshot()), close=AsyncMock())
    brief = AsyncMock(return_value={
        "governor": {"halted": False}, "positions": [], "resting_orders": [],
        "read_errors": [], "equity": 125.50, "cash": 116.25,
    })
    order = AsyncMock(return_value={"ok": True, "count": 1, "price_cents": 54, "dry": True})
    monkeypatch.setattr(bot.toolbox, "account_brief", brief)
    monkeypatch.setattr(bot.toolbox, "place_guarded_order", order)
    monkeypatch.setattr(bot.toolbox, "KalshiClient", lambda: client)
    return client, brief, order


@pytest.mark.parametrize("items", [
    [], ["a=0.2", "A=0.6"], ["ticker"], ["=0.5"], ["A=B=0.3"], [" A=0.8"],
    ["A=0"], ["A=1"], ["A=-1"], ["A=0.9 "], ["A=not-a-number"], ["A=Infinity"],
    ["A=NaN"], ["A=0.0_1"], ["A=1e-2"], ["A=0.99999999999999999999"],
    ["A?depth=0.5"], ["A#x=0.5"], ["A/B=0.5"], ["ß=0.2"], ["A"*101+"=.6"],
])
def test_watchlist_fails_before_reading_any_account(items):
    with pytest.raises(SystemExit):
        bot.parse_watchlist(items)
    assert bot.parse_watchlist(["kxa-1=.5", "B_2=0.25"]) == {"KXA-1": 0.5, "B_2": 0.25}


@pytest.mark.parametrize("module,args", [
    (bot, ["A=.8", "--live"]), (bot, ["A=.8", "--once", "--l"]),
    (bot, ["A=.8", "--once", "--liv"]), (bot, ["A=.8", "--on", "--live"]),
    (bot, ["A=.8", "B=.9", "--once", "--live"]),
    (bot, ["A=.8", "--interval", "30", "--live", "--once"]),
    (bot, ["A=.8", "--interval", "0"]), (bot, ["A=.8", "--interval", "-1"]),
    (single, ["A", "yes", "2", ".42", "--l"]), (single, ["A", "no", "1", ".11", "--liv"]),
])
async def test_invalid_switches_do_not_open_a_client(monkeypatch, module, args):
    make = Mock(side_effect=AssertionError("unexpected exchange access"))
    monkeypatch.setattr(sys, "argv", ["example", *args])
    monkeypatch.setattr(bot.toolbox if module is bot else single, "KalshiClient", make)
    with pytest.raises(SystemExit) as error:
        await module.main()
    assert error.value.code == 2
    make.assert_not_called()


@pytest.mark.parametrize("patch", [
    {"read_errors": ["unreadable"]}, {"read_errors": None}, {"positions": None},
    {"positions": [{}]}, {"resting_orders": {}}, {"resting_orders": [{"ticker": None}]},
    {"governor": {}}, {"governor": {"halted": 0}}, {"governor": {"halted": True}},
    {"governor": None}, {"cash": float("nan")}, {"equity": False},
    {"resting_orders": [{"ticker": "T"}]}, {"positions": [{"ticker": "T"}]},
])
async def test_bad_read_or_existing_exposure_skips_the_book(account, patch):
    client, brief, order = account
    brief.return_value.update(patch)
    await bot.cycle(client, {"T": 0.75}, True)
    client.get_orderbook.assert_not_awaited()
    order.assert_not_awaited()


@pytest.mark.parametrize("book", [
    None, {}, {"orderbook_fp": {}}, dict(snapshot(), error="retry"),
    dict(snapshot(), success=False), dict(snapshot(), ticker="WRONG"),
    {"orderbook_fp": {"yes_dollars": [], "no_dollars": [["0.40", "2"]]}},
    {"orderbook_fp": {"yes_dollars": [["0.52", "3"]], "no_dollars": [["0.50", "2"]]}},
    {"orderbook_fp": {"yes_dollars": [["0.52", "3"]], "no_dollars": [["0.46", "0.99"]]}},
    {"orderbook_fp": {"yes_dollars": [["0.52", "3"]], "no_dollars": [["0.4567", "2"]]}},
])
async def test_never_invent_a_tradable_ask(account, book):
    client, _, order = account
    client.get_orderbook.return_value = book
    await bot.cycle(client, {"T": 0.80}, True)
    order.assert_not_awaited()


async def test_preview_uses_depth_then_displays_the_guards_smaller_size(account, monkeypatch, capsys):
    client, _, order = account
    monkeypatch.setattr(sys, "argv", ["example", "t=.8", "--once"])
    await bot.main()
    request = order.await_args.kwargs
    assert request["dry"] is True and request["count"] == 2
    assert request["price"] == 0.54 and request["side"] == "yes"
    assert request["require_flat"] is True and request["min_net_edge_cents"] == 5
    message = capsys.readouterr().out.lower()
    assert "preview" in message and "1 at 54" in message and "filled" not in message
    assert "125.50" not in message and "116.25" not in message
    client.close.assert_awaited_once()


@pytest.mark.parametrize("receipt,description", [
    ({"ok": True, "order_state": "filled", "fill_count": 3}, "filled 3"),
    ({"ok": True, "order_state": "partial", "fill_count": 0.5}, "filled 0.5"),
    ({"ok": True, "order_state": "unfilled", "fill_count": 0}, "filled 0"),
    ({"ok": False, "order_state": "review", "reason": "outcome_unknown"}, "reconcile"),
    ({"ok": False, "reason": "pending_order", "order_state": "not_sent"}, "pending_order"),
    ({"ok": False, "order_state": "filled", "fill_count": 3, "journal_error": "write_failed"}, "reconcile"),
    ({"ok": True}, "reconcile"),
])
async def test_live_example_is_single_attempt_with_bounded_ioc(account, monkeypatch, capsys, receipt, description):
    client, _, order = account
    order.return_value = dict(receipt, count=3, price_cents=48, dry=False)
    monkeypatch.setattr(sys, "argv", ["example", "T=.25", "--once", "--live"])
    await bot.main()
    order.assert_awaited_once()
    terms = order.await_args.kwargs
    assert terms["dry"] is False and terms["require_flat"] is True
    assert terms["side"] == "no" and terms["price"] == 0.48
    assert terms["count"] == 3 and terms["type_"] == "market"
    assert terms["est_prob"] == 0.75 and terms["min_net_edge_cents"] == 5
    assert description in capsys.readouterr().out.lower()
    client.close.assert_awaited_once()


async def test_no_second_live_market_even_for_a_direct_caller(account):
    client, brief, order = account
    for value in ("false", 1, None):
        with pytest.raises(ValueError):
            await bot.cycle(client, {"T": 0.75}, value)
    with pytest.raises(ValueError):
        await bot.cycle(client, {"T": 0.75, "U": 0.25}, True)
    brief.assert_not_awaited()
    order.assert_not_awaited()


async def test_repeating_preview_remains_dry_and_closes_on_interrupt(account, monkeypatch):
    client, _, order = account
    pause = AsyncMock(side_effect=[None, asyncio.CancelledError])
    monkeypatch.setattr(sys, "argv", ["example", "T=.8", "--interval", "35"])
    monkeypatch.setattr(bot.asyncio, "sleep", pause)
    with pytest.raises(asyncio.CancelledError):
        await bot.main()
    assert order.await_count == 2 and all(c.kwargs["dry"] is True for c in order.await_args_list)
    assert pause.await_args.args == (35,)
    client.close.assert_awaited_once()


def test_example_decision_requires_margin_after_one_contract_fee():
    book = {"yes_ask": 0.50, "no_ask": 0.52}
    assert bot.decide("T", book, 0.568) is None
    assert bot.decide("T", book, 0.57)["side"] == "yes"
    assert bot.decide("T", book, 0.41)["side"] == "no"


@pytest.mark.parametrize("args", [
    ["--demo", "2", "--live"], ["--demo", "2", "T=.8", "--once", "--live"],
    ["--demo", "2", "T=.8"], ["--demo", "2", "--interval", "90"], ["--demo", "0"],
])
async def test_demo_never_combines_with_account_modes(account, args, monkeypatch):
    client, brief, order = account
    monkeypatch.setattr(sys, "argv", ["example", *args])
    with pytest.raises(SystemExit) as error:
        await bot.main()
    assert error.value.code == 2
    brief.assert_not_awaited()
    order.assert_not_awaited()


async def test_replay_and_preview_call_the_same_rule(account, monkeypatch, capsys):
    client, brief, order = account
    rule = Mock(return_value=None)
    monkeypatch.setattr(bot, "decide", rule)
    monkeypatch.setattr(sys, "argv", ["example", "--demo", "3"])
    await bot.main()
    assert rule.call_count == 48
    fields = {"yes_ask", "no_ask", "yes_depth", "no_depth"}
    assert all(set(c.args[1]) == fields for c in rule.call_args_list)
    message = capsys.readouterr().out.lower()
    assert "fictional" in message and "0 contracts" in message
    assert "48" in message and "forecast" in message
    brief.assert_not_awaited()
    client.get_orderbook.assert_not_awaited()
    await bot.cycle(client, {"T": 0.75}, False)
    assert rule.call_count == 49
    assert set(rule.call_args.args[1]) == fields
    order.assert_not_awaited()


@pytest.mark.parametrize("sample", [1, 2, 3, 4, 5, 6])
def test_standalone_replay_needs_no_dependencies_or_credentials(tmp_path, sample):
    import subprocess
    from pathlib import Path
    result = subprocess.run(
        [sys.executable, "-SB", "-m", "examples.06_custom_bot", "--demo", str(sample)],
        cwd=Path(__file__).resolve().parents[1], env={"HOME": str(tmp_path)},
        check=True, text=True, capture_output=True, timeout=15,
    )
    assert "Fictional" in result.stdout and "48" in result.stdout
    if sample == 1:
        assert "fees 110¢" in result.stdout and "forecast cost 48¢" in result.stdout
        assert "net -146¢" in result.stdout
    if sample == 6:
        assert "net -1255¢" in result.stdout
    assert not result.stderr and not list(tmp_path.iterdir())


@pytest.mark.parametrize("replacement", [
    {"price": None}, {"price": 0.55}, {"price": 0.20}, {"est_prob": 0.60},
])
async def test_edited_rule_cannot_widen_terms_or_skip_margin(account, monkeypatch, replacement):
    client, _, order = account
    def custom(ticker, book, prob):
        book["yes_ask"] = 0.55
        return {"price": 0.54, "side": "yes", "est_prob": 0.80, **replacement}

    monkeypatch.setattr(bot, "decide", custom)
    await bot.cycle(client, {"T": 0.8}, True)
    order.assert_not_awaited()


async def test_edited_rule_cannot_override_account_flags(account, monkeypatch):
    client, _, order = account

    def custom(ticker, book, prob):
        return {"side": "yes", "price": 0.54, "count": 10000, "est_prob": 0.80,
                "override_policy": True, "dry": False, "require_flat": False}

    monkeypatch.setattr(bot, "decide", custom)
    await bot.cycle(client, {"T": 0.8}, False)
    request = order.await_args.kwargs
    assert request["dry"] is True and request["require_flat"] is True
    assert "override_policy" not in request and request["count"] == 2
