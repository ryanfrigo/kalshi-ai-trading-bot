"""The five display scripts read every page of positions, and a bad page stops the
figures. Fakes only, with read methods alone, so an order would raise. No .env is loaded."""
import asyncio
import importlib.util
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from kalshi_toolbox.utils.database import DatabaseManager, TradeLog, Position

ROOT = Path(__file__).resolve().parent.parent


def _row(ticker, fp="5.00"):
    return {"ticker": ticker, "position_fp": fp, "market_exposure_dollars": "2.00"}


class Fake:
    def __init__(self, pages):
        self.pages = pages
        self.closed = 0

    async def get_positions(self, cursor=None, **_):
        reply = self.pages[cursor]
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def get_balance(self):
        return {"balance": 10_000}

    async def get_market(self, ticker):
        return {"market": {"yes_bid_dollars": "0.40", "yes_ask_dollars": "0.44",
                           "no_bid_dollars": "0.56", "no_ask_dollars": "0.60", "title": ticker}}

    async def close(self):
        self.closed += 1


TWO_PAGES = {None: {"market_positions": [_row("A")], "cursor": "next"},
             "next": {"market_positions": [_row("B", "-3.00"), _row("FLAT", "0")], "cursor": ""}}
BAD_LATER = {None: {"market_positions": [_row("A")], "cursor": "next"},
             "next": ConnectionError("down")}


def _load(relpath, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def script(tmp_path, monkeypatch):
    """Load a script with a fake Kalshi client and a temp database."""
    monkeypatch.chdir(tmp_path)

    def install(relpath, pages):
        mod = _load(relpath, "display_script_under_test")
        fake = Fake(pages)
        monkeypatch.setattr(mod, "KalshiClient", lambda: fake)
        monkeypatch.setattr(mod, "DatabaseManager",
                            lambda: DatabaseManager(db_path=str(tmp_path / "t.db")))
        return mod, fake

    return install


async def test_get_positions_counts_every_page(script, capsys):
    mod, fake = script("scripts/get_positions.py", TWO_PAGES)
    await mod.get_positions()
    out = capsys.readouterr().out
    assert "Total positions: 2" in out
    assert "A: 5.0 contracts" in out and "B: -3.0 contracts" in out
    assert "FLAT" not in out
    assert fake.closed == 1


async def test_get_positions_raises_on_a_bad_later_page(script, capsys):
    mod, fake = script("scripts/get_positions.py", BAD_LATER)
    with pytest.raises(ConnectionError):
        await mod.get_positions()
    assert "Total positions" not in capsys.readouterr().out
    assert fake.closed == 1


async def test_health_check_values_every_page(script):
    mod, fake = script("scripts/portfolio_health_check.py", TWO_PAGES)
    health = await mod.get_portfolio_health()
    assert [p["ticker"] for p in health["position_details"]] == ["A", "B"]
    assert health["positions_count"] == 2
    assert health["position_value"] == pytest.approx(5 * 0.42 + 3 * 0.58)
    assert fake.closed == 1


async def test_health_check_raises_on_a_bad_later_page(script):
    mod, fake = script("scripts/portfolio_health_check.py", BAD_LATER)
    with pytest.raises(ConnectionError):
        await mod.get_portfolio_health()
    assert fake.closed == 1


async def _settled_trade(mod):
    db = mod.DatabaseManager()
    await db.initialize()
    now = datetime.now()
    await db.add_trade_log(TradeLog(market_id="OLD", side="YES", entry_price=0.5, exit_price=0.6,
                                    quantity=1, pnl=0.1, entry_timestamp=now, exit_timestamp=now,
                                    rationale="t", strategy="s"))


THREE = {None: {"market_positions": [_row("A"), _row("B", "-3.00"), _row("C")], "cursor": ""}}


class FakeBadMarket(Fake):
    async def get_market(self, ticker):
        if ticker == "A":
            raise ConnectionError("down")
        if ticker == "B":
            return {}
        return await super().get_market(ticker)


async def test_health_check_names_positions_it_could_not_value(script, monkeypatch):
    mod, _ = script("scripts/portfolio_health_check.py", TWO_PAGES)
    monkeypatch.setattr(mod, "KalshiClient", lambda: FakeBadMarket(THREE))
    health = await mod.get_portfolio_health()
    assert health["unvalued_tickers"] == ["A", "B"]
    assert health["position_value"] == pytest.approx(5 * 0.42)


async def test_health_check_summary_marks_partial_totals(script, monkeypatch, capsys):
    mod, _ = script("scripts/portfolio_health_check.py", TWO_PAGES)
    monkeypatch.setattr(mod, "KalshiClient", lambda: FakeBadMarket(THREE))
    health = await mod.get_portfolio_health()
    mod.print_portfolio_summary(health)
    assert "PARTIAL: could not value A, B" in capsys.readouterr().out


async def test_health_check_summary_has_no_mark_when_all_valued(script, capsys):
    mod, _ = script("scripts/portfolio_health_check.py", TWO_PAGES)
    health = await mod.get_portfolio_health()
    mod.print_portfolio_summary(health)
    assert "PARTIAL" not in capsys.readouterr().out
    assert health["unvalued_tickers"] == []


NO_TICKER = {None: {"market_positions": [_row("A"), _row("", "2.00"), _row(None, "-1.00"), _row("", "0")],
                    "cursor": ""}}


async def test_health_check_names_a_position_with_no_ticker(script):
    mod, _ = script("scripts/portfolio_health_check.py", NO_TICKER)
    health = await mod.get_portfolio_health()
    assert health["unvalued_tickers"] == ["(unnamed position)", "(unnamed position)"]
    assert health["position_value"] == pytest.approx(5 * 0.42)


EMPTY = {None: {"market_positions": [], "cursor": ""}}


class NoBalance(Fake):
    async def get_balance(self):
        return {}


async def test_health_check_raises_on_a_balance_reply_with_no_balance(script, monkeypatch):
    mod, _ = script("scripts/portfolio_health_check.py", EMPTY)
    client = NoBalance(EMPTY)
    monkeypatch.setattr(mod, "KalshiClient", lambda: client)
    with pytest.raises(KeyError):
        await mod.get_portfolio_health()
    assert client.closed == 1


async def test_health_check_still_reads_a_real_zero_balance(script):
    mod, fake = script("scripts/portfolio_health_check.py", EMPTY)
    fake.get_balance = AsyncMock(return_value={"balance": 0})
    health = await mod.get_portfolio_health()
    assert health["available_cash"] == 0


