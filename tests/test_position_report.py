"""Read-only account risk checks. All positions and quotes are fictional."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import portfolio_risk


def position(ticker, quantity, exposure):
    return {"ticker": ticker, "position_fp": quantity, "market_exposure_dollars": exposure}


def quote(ticker, **fields):
    return {"market": {
        "ticker": ticker, "status": "active", "market_type": "binary",
        "notional_value_dollars": "1.0000", "close_time": "2099-01-01T00:00:00Z",
        "yes_bid_dollars": "0.4001", "no_bid_dollars": "0.5600", **fields,
    }}


class Reader:
    def __init__(self, rows, quotes):
        self.rows = rows
        self.quotes = quotes
        self.calls = []
        self.closed = False

    async def get_positions(self, **options):
        return {"market_positions": self.rows, "cursor": ""}

    async def get_market(self, ticker):
        self.calls.append(ticker)
        result = self.quotes[ticker]
        if isinstance(result, Exception):
            raise result
        return result

    async def close(self):
        self.closed = True


@pytest.fixture
def load(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args: False)

    def install(rows, quotes):
        source = Reader(rows, quotes)
        monkeypatch.setattr("kalshi_toolbox.clients.kalshi_client.KalshiClient", lambda: source)
        return source
    return install


async def test_every_hundredth_counts_bid_is_on_held_side_round_only_after_aggregation(load):
    reader = load([
        position("SIM-A", "0.50", "0.2200"),
        position("SIM-B", "-0.25", "0.1300"),
        position("SIM-C", "-0.01", "0.0025"),
        position("FLAT", "0.00", "0.00"),
    ], {t: quote(t) for t in ("SIM-A", "SIM-B", "SIM-C")})
    rows = await portfolio_risk.collect()
    assert reader.closed and reader.calls == ["SIM-A", "SIM-B", "SIM-C"]
    assert [r["side"] for r in rows] == ["yes", "no", "no"]
    s = portfolio_risk.summarize(rows, 0.50)
    assert s["complete"] and s["positions"] == s["marked"] == 3
    assert s["total_cost"] == 0.3525 and s["total_value_bid_marked"] == 0.34565
    assert s["by_family"][0]["exposure_pct_equity"] == 70.5


@pytest.mark.parametrize("invalid", [
    OSError("omit-this"), {}, {"error": "omit-this"}, quote("WRONG"),
    quote("SIM-A", status="closed"), quote("SIM-A", close_time="2001-01-01T00:00:00Z"),
    quote("SIM-A", status="active", result="yes"),
    quote("SIM-A", yes_bid_dollars="NaN"), quote("SIM-A", yes_bid_dollars="0.4e0"),
    quote("SIM-A", yes_bid_dollars="1.0001"), quote("SIM-A", yes_bid=10),
    quote("SIM-A", no_bid_dollars="0.6500"), quote("SIM-A", market_type="scalar"),
    quote("SIM-A", notional_value_dollars="0.5000"),
    {"market": {"ticker": "SIM-A", "status": "active"}},
])
async def test_missing_or_untrustworthy_quote_is_not_a_zero_bid(load, invalid):
    source = load([position("SIM-A", "1.00", "0.22")], {"SIM-A": invalid})
    rows = await portfolio_risk.collect()
    assert rows[0]["value"] is None and not rows[0]["mark_is_zero_bid"]
    s = portfolio_risk.summarize(rows, 100)
    assert not s["complete"] and s["marked"] == 0 and s["total_value_bid_marked"] is None
    assert s["by_family"][0]["value"] is None and s["unmarked_exposure"] == .22
    assert "omit-this" not in json.dumps(s) and "SIM-A" not in json.dumps(s)
    assert source.closed


async def test_zero_bid_and_failed_read_have_distinct_counts_and_known_exposure(load):
    load([
        position("SIM-A", "2", "0.34"), position("SIM-B", "-2", "0.87"),
        position("OTHER-A", "1.00", "0.31"),
    ], {"SIM-A": quote("SIM-A", yes_bid_dollars="0"), "SIM-B": TimeoutError("private"),
        "OTHER-A": quote("OTHER-A")})
    rows = await portfolio_risk.collect()
    s = portfolio_risk.summarize(rows, 100)
    assert s["by_family"][0]["zero_bid"] == 1
    assert s["by_family"][0]["unavailable"] == 1
    assert s["by_family"][1]["value"] == .4001
    assert not s["complete"] and s["marked"] == 1
    assert s["marked_subtotal"] == .4001 and s["unmarked_exposure"] == 1.21
    assert s["total_cost"] == 1.52 and s["total_value_bid_marked"] is None


@pytest.mark.parametrize("invalid", [
    position("B", "0.001", "0.2"), position("B", "NaN", "0.2"),
    *[position("B", "0.2", x) for x in ("", None, False, "NaN", "-1", "1e-3", "0.1234567")],
    position("A", "-1", "0.1"), {"ticker": "B", "position_fp": "1"},
])
async def test_entire_inventory_verified_before_looking_up_quotes(load, invalid):
    source = load([position("A", "1", "0.5"), invalid], {"A": quote("A")})
    with pytest.raises(ValueError):
        await portfolio_risk.collect()
    assert source.closed and not source.calls


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), False, None])
def test_never_invent_an_equity_denominator(value):
    with pytest.raises(ValueError):
        portfolio_risk.summarize([], value)


def test_empty_verified_book_has_a_real_zero_total():
    out = portfolio_risk.summarize([], 10)
    assert out["complete"] and out["total_value_bid_marked"] == 0 and out["positions"] == 0


def test_demo_needs_no_account_network_or_site_packages(tmp_path):
    script = Path(portfolio_risk.__file__).resolve()
    p = subprocess.run([sys.executable, "-ISB", str(script), "--demo", "--json"],
                       cwd=tmp_path, capture_output=True, text=True, timeout=8)
    assert p.returncode == 0, p.stderr
    s = json.loads(p.stdout)
    assert s["source"] == "fictional" and s["marked"] == 2 and s["positions"] == 4
    assert s["total_value_bid_marked"] is None and s["marked_subtotal"] == .35255
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("flag", [[], ["--equity", "0"], ["--equity", "-10"], ["--equity", "nan"],
                                  ["--equity", "1e99"], ["--equ", "10"], ["--demo", "--equity", "10"]])
def test_bad_options_stop_before_constructing_client(monkeypatch, flag, capsys):
    monkeypatch.setattr("kalshi_toolbox.clients.kalshi_client.KalshiClient",
                        lambda: pytest.fail("invalid arguments must not start account reads"))
    with pytest.raises(SystemExit) as err:
        portfolio_risk.main(flag)
    assert err.value.code == 2 and not capsys.readouterr().out


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_account_summary_masks_series_and_always_omits_individual_tickers(load, capsys, extra):
    ticker = "SYNTHETIC-OMIT"
    reader = load([position(ticker, "0.01", "0.003")], {ticker: quote(ticker)})
    portfolio_risk.main(["--equity", "200", *extra])
    out = capsys.readouterr().out
    assert reader.closed and "SYNTHETIC" not in out and "Group 1" in out
    if extra:
        result = json.loads(out)
        assert result["source"] == "account" and result["total_value_bid_marked"] == .004001
    portfolio_risk.main(["--equity", "200", "--show-families", *extra])
    named = capsys.readouterr().out
    assert "SYNTHETIC" in named and ticker not in named


def test_failed_inventory_withholds_the_whole_report_and_keeps_details_private(load, capsys):
    reader = load([position("OMIT-ME", "1", "not-an-amount")], {})
    with pytest.raises(SystemExit) as err:
        portfolio_risk.main(["--equity", ".50", "--json"])
    result = capsys.readouterr()
    assert err.value.code == 2 and reader.closed and not result.out
    assert "Cannot verify account exposure" in result.err
    assert "OMIT" not in result.err and "not-an-amount" not in result.err and "Traceback" not in result.err


def test_fictional_summary_never_reads_a_real_client(monkeypatch, capsys):
    monkeypatch.setattr("kalshi_toolbox.clients.kalshi_client.KalshiClient",
                        lambda: pytest.fail("unexpected account read"))
    portfolio_risk.main(["--demo"])
    out = capsys.readouterr().out
    assert "Fictional" in out and "Bid value withheld" in out
    assert "2 of 4" in out and "$1.36" in out and "$0.35255" in out
