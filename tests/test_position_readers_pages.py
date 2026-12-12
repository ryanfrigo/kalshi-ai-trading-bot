"""The risk report reads every page of positions.
Fakes only, with read methods alone, so an order would raise. No .env is loaded."""
import pytest

from scripts import portfolio_risk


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
        return {"market": {"yes_bid_dollars": "0.40", "no_bid_dollars": "0.56"}}

    async def close(self):
        self.closed += 1


TWO_PAGES = {None: {"market_positions": [_row("A")], "cursor": "next"},
             "next": {"market_positions": [_row("B", "-3.00"), _row("FLAT", "0")], "cursor": ""}}
BAD_LATER = {None: {"market_positions": [_row("A")], "cursor": "next"},
             "next": ConnectionError("down")}


@pytest.fixture
def risk_client(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)

    def install(pages):
        fake = Fake(pages)
        monkeypatch.setattr("kalshi_toolbox.clients.kalshi_client.KalshiClient", lambda: fake)
        return fake

    return install


async def test_risk_report_counts_every_page(risk_client):
    fake = risk_client(TWO_PAGES)
    rows = await portfolio_risk.collect()
    assert [r["ticker"] for r in rows] == ["A", "B"]
    assert fake.closed == 1


@pytest.mark.parametrize("pages", [BAD_LATER, {None: {}}])
async def test_risk_report_refuses_a_partial_book(risk_client, pages):
    fake = risk_client(pages)
    with pytest.raises((ConnectionError, RuntimeError)):
        await portfolio_risk.collect()
    assert fake.closed == 1
