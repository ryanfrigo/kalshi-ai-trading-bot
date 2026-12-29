"""The simulated exchange, the replay engine, the demo and the backtest command.

Nothing here touches the network: the exchange is in memory and outcome fetches
go to a fake client.
"""
import gzip
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from kalshi_toolbox.cli import build_parser
from kalshi_toolbox.clients.kalshi_client import KalshiAPIError
from kalshi_toolbox.data import corpus, outcomes as outcomes_mod
from kalshi_toolbox.data.scan import best_book
from kalshi_toolbox.sim import SimExchange, format_report, replay, summarize
from kalshi_toolbox.sim import commands
from kalshi_toolbox.sim.synthetic import demo_days, demo_decide

T0 = datetime(2030, 1, 1, 15, 0, tzinfo=timezone.utc)


def row(ticker="M-1", yes_bid=0.38, yes_ask=0.40, day=0, cat="Cat", **extra):
    now = T0 + timedelta(days=day)
    return {"ts": now.isoformat(), "ticker": ticker, "cat": cat,
            "yes_bid": yes_bid, "yes_ask": yes_ask,
            "no_bid": round(1 - yes_ask, 2), "no_ask": round(1 - yes_bid, 2),
            "last": yes_ask, "vol24": 5000.0, "vol": 9000.0, "oi": 100.0,
            "close": (T0 + timedelta(days=5)).isoformat(), **extra}


def outcome(yes_value, day=5):
    return {"yes_value": yes_value, "result": "yes" if yes_value == 1 else "no",
            "settled_ts": (T0 + timedelta(days=day)).isoformat()}


def buy_yes(market):
    return {"side": "yes", "est_prob": 0.6}


# ---------------------------------------------------------------------------
# SimExchange
# ---------------------------------------------------------------------------

async def test_buy_fills_at_the_ask_and_pays_the_taker_fee():
    ex = SimExchange(cash=1000.0)
    ex.load_day(T0, [row()])
    resp = await ex.place_order(ticker="M-1", side="yes", action="buy", count=10, yes_price=40)
    assert resp["order"]["average_fill_price"] == "0.4000" and resp["order"]["fill_count"] == "10.00"
    # 10 x $0.40 = $4.00, fee ceil(0.07 * 10 * 0.4 * 0.6 * 100) = 17 cents
    assert ex.cash_cents == 100_000 - 400 - 17
    assert ex.fees_cents == 17
    bal = await ex.get_balance()
    assert bal == {"balance": 99_583, "portfolio_value": 380}     # marked at the 38c bid


async def test_limit_below_the_ask_does_not_fill_and_nothing_rests():
    ex = SimExchange()
    ex.load_day(T0, [row()])
    resp = await ex.place_order(ticker="M-1", side="yes", action="buy", count=10, yes_price=39)
    assert resp["order"]["remaining_count"] == "0.00" and resp["order"]["fill_count"] == "0.00"
    assert ex.positions == {} and ex.cash_cents == 100_000
    assert (await ex.get_orders(status="resting")) == {"orders": [], "cursor": ""}


async def test_buy_shrinks_to_what_cash_covers_fee_included():
    ex = SimExchange(cash=1.00)
    ex.load_day(T0, [row(yes_bid=0.48, yes_ask=0.50)])
    resp = await ex.place_order(ticker="M-1", side="yes", action="buy", count=2, yes_price=50)
    # 2 contracts cost 100c + 4c fee > 100c of cash, so only 1 fills (50c + 2c fee)
    assert resp["order"]["fill_count"] == "1.00"
    assert ex.cash_cents == 48


async def test_no_side_buy_and_position_rows_are_signed():
    ex = SimExchange()
    ex.load_day(T0, [row()])
    await ex.place_order(ticker="M-1", side="no", action="buy", count=5, no_price=62)
    rows = (await ex.get_positions())["market_positions"]
    assert rows == [{"ticker": "M-1", "position_fp": "-5.00",
                     "market_exposure_dollars": "3.10", "total_traded_dollars": "3.10"}]
    assert (await ex.get_positions(ticker="OTHER"))["market_positions"] == []
    via_request = await ex._make_authenticated_request(
        "GET", "/trade-api/v2/portfolio/positions", params={"limit": 200})
    assert via_request["market_positions"] == rows


async def test_unknown_market_and_unsimulated_endpoints_raise():
    ex = SimExchange()
    ex.load_day(T0, [row()])
    with pytest.raises(KalshiAPIError):
        await ex.get_market("NOPE")
    with pytest.raises(KalshiAPIError):
        await ex.place_order(ticker="NOPE", side="yes", action="buy", count=1, yes_price=50)
    with pytest.raises(KalshiAPIError):
        await ex._make_authenticated_request("POST", "/trade-api/v2/portfolio/events/orders")


async def test_orderbook_round_trips_through_best_book():
    ex = SimExchange()
    ex.load_day(T0, [row(yes_bid=0.38, yes_ask=0.40)])
    book = best_book(await ex.get_orderbook("M-1"))
    assert (book["yes_bid"], book["yes_ask"], book["no_bid"], book["no_ask"]) == (0.38, 0.40, 0.60, 0.62)


def test_best_book_keeps_sub_cent_asks():
    book = best_book({"orderbook_fp": {"yes_dollars": [["0.9500", "5"]], "no_dollars": [["0.0460", "5"]]}})
    assert (book["yes_ask"], book["no_ask"]) == (0.954, 0.05)


@pytest.mark.parametrize("side,yes_value,payout_cents", [
    ("yes", 1.0, 1000), ("yes", 0.0, 0), ("no", 0.0, 1000), ("no", 1.0, 0), ("yes", 0.25, 250),
])
async def test_settlement_pays_the_held_side(side, yes_value, payout_cents):
    ex = SimExchange()
    ex.load_day(T0, [row()])
    await ex.place_order(ticker="M-1", side=side, action="buy", count=10, type_="market")
    cash_after_buy = ex.cash_cents
    ex.load_day(T0 + timedelta(days=4), [])
    assert ex.settle({"M-1": outcome(yes_value)}) == []           # not settled yet
    ex.load_day(T0 + timedelta(days=5), [])
    (trade,) = ex.settle({"M-1": outcome(yes_value)})
    assert ex.cash_cents == cash_after_buy + payout_cents
    assert ex.positions == {}
    assert trade["pnl"] == pytest.approx((payout_cents - 100_000 + cash_after_buy) / 100)
    assert trade["won"] is {1000: True, 0: False}.get(payout_cents)  # a fractional payout is neither


async def test_sell_closes_at_the_bid_and_charges_a_second_fee():
    ex = SimExchange()
    ex.load_day(T0, [row()])
    await ex.place_order(ticker="M-1", side="yes", action="buy", count=10, yes_price=40)
    ex.load_day(T0 + timedelta(days=1), [row(yes_bid=0.50, yes_ask=0.52, day=1)])
    resp = await ex.place_order(ticker="M-1", side="yes", action="sell", count=10, yes_price=50)
    assert resp["order"]["fill_count"] == "10.00" and ex.positions == {}
    # bought 400 + 17 fee, sold 500 - 18 fee (ceil(0.07*10*0.5*0.5*100) = 18)
    assert ex.cash_cents == 100_000 - 417 + 482
    (trade,) = ex.closed
    assert trade["how"] == "sold" and trade["pnl"] == pytest.approx(0.65)


async def test_held_position_keeps_its_last_mark_when_the_market_leaves_the_snapshot():
    ex = SimExchange()
    ex.load_day(T0, [row()])
    await ex.place_order(ticker="M-1", side="yes", action="buy", count=10, yes_price=40)
    ex.load_day(T0 + timedelta(days=1), [row(yes_bid=0.30, yes_ask=0.32, day=1)])
    assert (await ex.get_balance())["portfolio_value"] == 300
    ex.load_day(T0 + timedelta(days=2), [])
    assert (await ex.get_balance())["portfolio_value"] == 300


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------

async def test_replay_accounts_for_one_winning_trade_to_the_cent(tmp_path):
    days = [(T0 + timedelta(days=d), [row(day=d)] if d < 5 else []) for d in range(7)]
    result = await replay(days, buy_yes, {"M-1": outcome(1.0)}, workdir=str(tmp_path))
    assert len(result.entries) == 1                               # one entry per ticker
    (trade,) = result.trades
    assert trade["pnl"] == pytest.approx(10.00 - 4.00 - 0.17)
    assert result.end_equity == pytest.approx(1005.83) and result.end_cash == result.end_equity
    assert result.open == [] and result.fees == pytest.approx(0.17)
    s = summarize(result)
    assert (s["fills"], s["settled"], s["win_rate"], s["closed_pnl"]) == (1, 1, 1.0, 5.83)
    assert s["brier_model"] == pytest.approx(0.16) and s["brier_book"] == pytest.approx(0.36)
    assert s["enough_to_judge"] is False
    assert "too few to judge" in format_report(s)


async def test_a_fractional_payout_is_not_a_win_and_is_not_scored(tmp_path):
    days = [(T0 + timedelta(days=d), [row("M-1", day=d), row("M-2", day=d)] if d < 5 else []) for d in range(7)]
    outcomes = {"M-1": outcome(1.0), "M-2": outcome(0.5)}
    s = summarize(await replay(days, buy_yes, outcomes, workdir=str(tmp_path / "a")))
    assert (s["settled"], s["win_rate"]) == (2, 1.0)
    assert s["closed_pnl"] == pytest.approx(5.83 + 0.83)
    assert sum(c["wins"] for c in s["by_category"].values()) == 1
    assert s["brier_model"] == pytest.approx(0.16) and s["brier_book"] == pytest.approx(0.36)
    only = summarize(await replay(days, buy_yes, {"M-2": outcome(0.5)}, workdir=str(tmp_path / "b")))
    assert only["win_rate"] is None and "brier_model" not in only
    assert "win rate n/a" in format_report(only)


async def test_replay_writes_its_state_under_the_workdir_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    work = tmp_path / "work"
    await replay([(T0, [row()])], buy_yes, {}, workdir=str(work))
    assert (work / "risk_governor_state.json").exists()
    assert len((work / "decision_journal.jsonl").read_text().splitlines()) == 1
    assert not (tmp_path / "data").exists()


async def test_position_without_an_outcome_stays_open_and_out_of_the_pnl():
    result = await replay([(T0, [row()])], buy_yes, {})
    s = summarize(result)
    assert (s["fills"], s["settled"], s["open"], s["closed_pnl"]) == (1, 0, 1, 0.0)
    assert result.open[0]["ticker"] == "M-1" and s["open_cost"] == 4.0
    assert "not in the closed P&L" in format_report(s)


async def test_the_position_cap_applies_in_a_replay():
    def huge(market):
        return {"side": "yes", "est_prob": 0.9, "count": 100000}

    result = await replay([(T0, [row(yes_bid=0.48, yes_ask=0.50)])], huge, {}, cash=1000.0)
    assert result.entries[0]["count"] == 193  # 193 x 50c + 338c estimated fees fits the $100 cap.


async def test_a_manual_halt_file_blocks_every_buy(tmp_path):
    (tmp_path / "TRADING_HALTED").write_text("stop")
    result = await replay([(T0, [row()]), (T0 + timedelta(days=1), [row(day=1)])],
                          buy_yes, {}, workdir=str(tmp_path))
    assert result.entries == [] and result.halted_days == 2


async def test_a_drawdown_halts_new_buys_on_later_days():
    def all_in(market):
        return {"side": "yes", "est_prob": 0.9, "count": 100000}

    tickers = [f"M-{i}" for i in range(10)]
    day0 = [row(t, 0.48, 0.50) for t in tickers]
    day1 = [row(t, 0.20, 0.22, day=1) for t in tickers] + [row("NEW", 0.48, 0.50, day=1)]
    seen = []
    result = await replay([(T0, day0), (T0 + timedelta(days=1), day1)], all_in, {},
                          on_day=seen.append)
    # Day 0: buying at the ask and marking at the bid, plus fees, costs more than 5%
    # of equity before the tenth position, so the daily-loss limit stops the buying.
    assert seen[0]["halted"] and "DAILY_LOSS" in seen[0]["reasons"][0]
    assert 5 <= len(seen[0]["bought"]) < 10
    assert seen[1]["halted"] and any("DRAWDOWN" in r for r in seen[1]["reasons"])
    assert seen[1]["bought"] == [] and all(e["ticker"] != "NEW" for e in result.entries)
    assert result.halted_days == 2


async def test_a_market_that_has_already_settled_is_never_bought():
    days = [(T0 + timedelta(days=d), [row(day=d)]) for d in range(4)]
    result = await replay(days, buy_yes, {"M-1": outcome(1.0, day=2)})
    assert [e["date"] for e in result.entries] == ["2030-01-01"]
    assert len(result.trades) == 1


async def test_max_orders_per_day_is_respected():
    rows = [row(f"M-{i}") for i in range(8)]
    result = await replay([(T0, rows)], buy_yes, {}, max_orders_per_day=3)
    assert len(result.entries) == 3


@pytest.mark.parametrize("bad", [
    "buy", {"side": "maybe", "est_prob": 0.5}, {"side": "yes"}, {"side": "yes", "est_prob": 1.5},
])
async def test_a_malformed_decision_is_an_error_not_a_silent_skip(bad):
    with pytest.raises(ValueError, match="decide"):
        await replay([(T0, [row()])], lambda m: bad, {})


@pytest.mark.parametrize("count", [0, False, True, -1, 1.5, "3", float("nan")])
async def test_replay_never_substitutes_a_size_for_an_invalid_decision(count):
    with pytest.raises(ValueError, match="decide.*count"):
        await replay([(T0, [row()])], lambda m: {**buy_yes(m), "count": count})


@pytest.mark.parametrize("count", [0, False, None, -1, 2.1, "1"])
async def test_invalid_default_count_has_no_side_effects(count, tmp_path):
    work = tmp_path / "invalid"
    with pytest.raises(ValueError, match="count"):
        await replay([], buy_yes, count=count, workdir=str(work))
    assert not work.exists()


async def test_replay_distinguishes_skip_default_and_explicit_size():
    def decide(market):
        match market["ticker"]:
            case "M-1":
                return None
            case "M-2":
                return buy_yes(market)
            case "M-3":
                return {**buy_yes(market), "count": None}
            case _:
                return {**buy_yes(market), "count": 2}

    result = await replay([(T0, [row(f"M-{i}") for i in range(1, 5)])], decide, count=7)
    assert [(e["ticker"], e["count"]) for e in result.entries] == [
        ("M-2", 7), ("M-3", 7), ("M-4", 2)
    ]


@pytest.mark.parametrize("change", [
    {"est_prob": True}, {"est_prob": False}, {"est_prob": 10**400},
    {"price": 0.399}, {"price": 0.0}, {"price": True}, {"price": 45},
    {"price": "0.45"}, {"price": float("nan")}, {"price": float("inf")},
])
async def test_replay_does_not_silently_round_a_limit_or_guess_a_probability(change):
    with pytest.raises(ValueError, match="decide"):
        await replay([(T0, [row()])], lambda m: {**buy_yes(m), **change})


async def test_a_limit_below_the_ask_is_counted_as_no_fill():
    def lowball(market):
        return {"side": "yes", "est_prob": 0.6, "price": 0.30}

    result = await replay([(T0, [row()])], lowball, {})
    assert result.entries == [] and result.refused == {"no_fill": 1}


# ---------------------------------------------------------------------------
# generated demo data
# ---------------------------------------------------------------------------

def test_demo_data_is_deterministic_and_well_formed():
    days, outs = demo_days(seed=3, n_days=20)
    again, outs_again = demo_days(seed=3, n_days=20)
    assert days == again and outs == outs_again
    assert days != demo_days(seed=4, n_days=20)[0]
    assert len(days) == 20
    tickers = set()
    for now, rows in days:
        for r in rows:
            tickers.add(r["ticker"])
            assert r["ticker"].startswith("DEMO-") and r["cat"].startswith("Demo ")
            assert 0 < r["yes_bid"] < r["yes_ask"] < 1
            assert r["no_ask"] == pytest.approx(1 - r["yes_bid"])
            assert r["no_bid"] == pytest.approx(1 - r["yes_ask"])
            assert r["close"] > now.isoformat()
    assert tickers and tickers <= set(outs)
    assert all(o["yes_value"] in (0.0, 1.0) for o in outs.values())


def test_demo_rule_needs_a_net_edge():
    base = row(yes_bid=0.48, yes_ask=0.50)
    assert demo_decide({**base, "model_prob": 0.52}) is None
    assert demo_decide({**base, "model_prob": 0.62})["side"] == "yes"
    assert demo_decide({**base, "model_prob": 0.30})["side"] == "no"


def test_demo_shows_both_bots_and_writes_nothing(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(runtime))    # where a governor-state leak would land
    monkeypatch.chdir(tmp_path)                               # where a journal or policy leak would land
    lines = []
    out = commands.run_demo(quiet=True, out=lines.append)
    text = "\n".join(lines)
    assert "no keys" in text and "reckless" in text and "06_custom_bot.py" in text
    # The default seed is chosen so the two reports tell the story the README tells.
    assert out["good"]["closed_pnl"] > 0 and out["good"]["max_drawdown_pct"] < 5
    assert out["reckless"]["closed_pnl"] < 0 and out["reckless"]["max_drawdown_pct"] > 15
    assert out["reckless"]["refused"]["size capped to 0"] > 0
    # The figures the README quotes for the default seed.
    assert (out["good"]["closed_pnl"], out["reckless"]["closed_pnl"]) == (53.41, -485.69)
    assert (out["reckless"]["halted_days"], out["reckless"]["days"]) == (19, 30)
    assert out["reckless"]["max_drawdown_pct"] == 48.6
    assert "19 of 30 days" in text and "48.6%" in text
    assert list(tmp_path.iterdir()) == []


def test_demo_prints_a_line_per_day_unless_quiet():
    lines = []
    commands.run_demo(days=8, out=lines.append)
    assert sum(1 for line in lines if line.startswith("  2030-01-")) == 16   # 8 days, 2 bots


# ---------------------------------------------------------------------------
# outcomes
# ---------------------------------------------------------------------------

def test_parse_outcome_reads_settled_markets_only():
    settled = {"status": "finalized", "result": "yes", "settlement_ts": "2030-01-06T00:00:00Z",
               "settlement_value_dollars": "1.0000"}
    assert outcomes_mod.parse_outcome(settled) == {
        "yes_value": 1.0, "result": "yes", "settled_ts": "2030-01-06T00:00:00Z"}
    assert outcomes_mod.parse_outcome({**settled, "result": "no", "settlement_value_dollars": "0.0000"})["yes_value"] == 0.0
    assert outcomes_mod.parse_outcome({**settled, "result": "", "settlement_value_dollars": "0.2500"})["yes_value"] == 0.25
    no_value = {k: v for k, v in settled.items() if k != "settlement_value_dollars"}
    assert outcomes_mod.parse_outcome(no_value)["yes_value"] == 1.0
    assert outcomes_mod.parse_outcome({**no_value, "result": ""}) is None
    assert outcomes_mod.parse_outcome({**settled, "status": "active"}) is None
    assert outcomes_mod.parse_outcome({**settled, "settlement_ts": None}) is None
    assert outcomes_mod.parse_outcome({**settled, "settlement_value_dollars": "7"}) is None
    assert outcomes_mod.parse_outcome(None) is None


def test_outcome_cache_round_trip(tmp_path):
    path = tmp_path / "corpus" / "outcomes.jsonl"
    assert outcomes_mod.load_outcomes(path) == {}
    outcomes_mod.save_outcomes(path, {"B": outcome(0.0), "A": outcome(1.0)})
    outcomes_mod.save_outcomes(path, {})
    outcomes_mod.save_outcomes(path, {"C": outcome(1.0)})
    assert outcomes_mod.load_outcomes(path) == {"A": outcome(1.0), "B": outcome(0.0), "C": outcome(1.0)}


class FakeOutcomeClient:
    def __init__(self, live, historical):
        self.live, self.historical, self.calls = live, historical, []

    async def _make_authenticated_request(self, method, path, params=None):
        asked = params["tickers"].split(",")
        self.calls.append((path, asked))
        source = self.live if path == outcomes_mod.LIVE_PATH else self.historical
        return {"markets": [{"ticker": t, **source[t]} for t in asked if t in source]}


async def test_fetch_outcomes_falls_back_to_the_historical_endpoint():
    done = {"status": "finalized", "result": "yes", "settlement_ts": "2030-01-06T00:00:00Z",
            "settlement_value_dollars": "1.0000"}
    client = FakeOutcomeClient(live={"A": done, "OPEN": {"status": "active"}}, historical={"OLD": done})
    found = await outcomes_mod.fetch_outcomes(client, ["OLD", "A", "OPEN", "A"])
    assert set(found) == {"A", "OLD"}
    assert client.calls == [(outcomes_mod.LIVE_PATH, ["A", "OLD", "OPEN"]),
                            (outcomes_mod.HISTORICAL_PATH, ["OLD", "OPEN"])]


async def test_fetch_outcomes_batches_requests():
    client = FakeOutcomeClient(live={}, historical={})
    await outcomes_mod.fetch_outcomes(client, [f"T{i:03d}" for i in range(90)], batch=40)
    assert [len(asked) for path, asked in client.calls if path == outcomes_mod.LIVE_PATH] == [40, 40, 10]


# ---------------------------------------------------------------------------
# corpus readers and the backtest command
# ---------------------------------------------------------------------------

def write_day(folder: Path, day: int, rows) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    date = T0 + timedelta(days=day)
    path = folder / f"markets_{date:%Y%m%d}.jsonl.gz"
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def test_corpus_files_sort_and_filter_by_date(tmp_path):
    for d in (2, 0, 1):
        write_day(tmp_path, d, [row(day=d)])
    (tmp_path / "books_20300101.jsonl.gz").write_text("")
    names = [p.name for p in corpus.corpus_files(tmp_path)]
    assert names == ["markets_20300101.jsonl.gz", "markets_20300102.jsonl.gz", "markets_20300103.jsonl.gz"]
    assert [p.name for p in corpus.corpus_files(tmp_path, "20300102", "20300102")] == ["markets_20300102.jsonl.gz"]
    assert corpus.corpus_files(tmp_path / "missing") == []


def test_read_day_uses_the_row_time_and_falls_back_to_the_file_date(tmp_path):
    now, rows = corpus.read_day(write_day(tmp_path, 1, [row(day=1)]))
    assert now == T0 + timedelta(days=1) and rows[0]["ticker"] == "M-1"
    now, rows = corpus.read_day(write_day(tmp_path, 3, []))
    assert now == datetime(2030, 1, 4, tzinfo=timezone.utc) and rows == []


STRATEGY = '''
def decide(market):
    if market["ticker"].startswith("BUY"):
        return {"side": "yes", "est_prob": 0.6}
    return None
'''


@pytest.fixture
def small_corpus(tmp_path):
    folder = tmp_path / "corpus"
    for d in range(3):
        write_day(folder, d, [row("BUY-1", day=d), row("SKIP-1", day=d)])
    strategy = tmp_path / "strategy.py"
    strategy.write_text(STRATEGY)
    return folder, strategy


def test_load_decide_reports_a_missing_file_or_function(tmp_path, small_corpus):
    _, strategy = small_corpus
    assert commands.load_decide(str(strategy))({"ticker": "BUY-9"})["side"] == "yes"
    with pytest.raises(SystemExit, match="not found"):
        commands.load_decide(str(tmp_path / "nope.py"))
    empty = tmp_path / "empty.py"
    empty.write_text("x = 1\n")
    with pytest.raises(SystemExit, match="no decide"):
        commands.load_decide(str(empty))


def test_prefilter_keeps_acted_rows_and_their_later_marks_and_skips_a_damaged_file(small_corpus):
    folder, strategy = small_corpus
    (folder / "markets_20300104.jsonl.gz").write_bytes(b"\x1f\x8b\x08\x00 not really gzip")
    notes = []
    days = commands.prefilter(corpus.corpus_files(folder), commands.load_decide(str(strategy)), notes.append)
    assert [[r["ticker"] for r in rows] for _, rows in days] == [["BUY-1"]] * 3
    assert any("skipped markets_20300104.jsonl.gz" in n for n in notes)


def test_backtest_offline_uses_the_cache_and_prints_a_report(small_corpus):
    folder, strategy = small_corpus
    outcomes_mod.save_outcomes(folder / "outcomes.jsonl", {"BUY-1": outcome(1.0, day=2)})
    lines = []
    code = commands.run_backtest(str(strategy), corpus_dir=str(folder), fetch=False,
                                 out=lines.append, log=lambda m: None)
    text = "\n".join(lines)
    assert code == 0
    assert "Backtest: strategy.py, 3 daily snapshots" in text
    assert "fills 1   settled 1   still open 0" in text and "closed P&L $+5.83" in text


def test_backtest_json_output_parses(small_corpus):
    folder, strategy = small_corpus
    lines = []
    commands.run_backtest(str(strategy), corpus_dir=str(folder), fetch=False, as_json=True,
                          out=lines.append, log=lambda m: None)
    data = json.loads("\n".join(lines))
    assert data["summary"]["open"] == 1 and data["summary"]["snapshots"] == 3
    assert data["open"][0]["ticker"] == "BUY-1" and data["trades"] == []


def test_backtest_fetches_missing_outcomes_once_and_caches_them(small_corpus, monkeypatch):
    folder, strategy = small_corpus
    asked = []

    async def fake_fetch(tickers):
        asked.append(sorted(tickers))
        return {"BUY-1": outcome(0.0, day=2)}

    monkeypatch.setattr(commands, "_fetch", fake_fetch)
    lines = []
    commands.run_backtest(str(strategy), corpus_dir=str(folder), out=lines.append, log=lambda m: None)
    assert asked == [["BUY-1"]]
    assert outcomes_mod.load_outcomes(folder / "outcomes.jsonl") == {"BUY-1": outcome(0.0, day=2)}
    assert "settled 1" in "\n".join(lines) and "closed P&L $-4.17" in "\n".join(lines)


def test_backtest_survives_a_failed_fetch(small_corpus, monkeypatch):
    folder, strategy = small_corpus

    async def no_keys(tickers):
        raise RuntimeError("no API key")

    monkeypatch.setattr(commands, "_fetch", no_keys)
    lines, notes = [], []
    assert commands.run_backtest(str(strategy), corpus_dir=str(folder), out=lines.append, log=notes.append) == 0
    assert any("Could not fetch outcomes" in n for n in notes)
    assert "still open 1" in "\n".join(lines)


def test_backtest_with_no_snapshots_says_how_to_capture_them(tmp_path, small_corpus):
    _, strategy = small_corpus
    lines = []
    assert commands.run_backtest(str(strategy), corpus_dir=str(tmp_path / "none"),
                                 out=lines.append, log=lambda m: None) == 1
    assert "kalshi_toolbox.data.corpus" in lines[0]


def test_cli_has_demo_and_backtest_commands():
    parser = build_parser()
    demo = parser.parse_args(["demo"])
    assert (demo.days, demo.seed, demo.quiet) == (30, 6, False)
    bt = parser.parse_args(["backtest", "--strategy", "s.py", "--no-fetch", "--start", "20300101"])
    assert (bt.strategy, bt.no_fetch, bt.corpus, bt.cash, bt.count) == ("s.py", True, "data/corpus", 1000.0, 10)
    with pytest.raises(SystemExit):
        parser.parse_args(["backtest"])


def test_the_example_strategy_file_is_a_zero_edge_baseline():
    decide = commands.load_decide(str(Path(__file__).resolve().parent.parent / "examples" / "07_backtest_strategy.py"))
    near = (T0 + timedelta(days=3)).isoformat()
    favorite = {**row(yes_bid=0.70, yes_ask=0.72), "close": near}
    order = decide(favorite)
    assert order["side"] == "yes" and order["est_prob"] == 0.72
    no_favorite = {**row(yes_bid=0.20, yes_ask=0.22), "close": near}
    assert decide(no_favorite)["side"] == "no" and decide(no_favorite)["est_prob"] == pytest.approx(0.80)
    assert decide({**row(yes_bid=0.48, yes_ask=0.50), "close": near}) is None        # no favorite
    assert decide({**favorite, "vol24": 10.0}) is None                              # dead book
    assert decide({**favorite, "close": (T0 + timedelta(days=30)).isoformat()}) is None
    assert decide({**favorite, "close": "not a date"}) is None


# ---------------------------------------------------------------------------
# found in review
# ---------------------------------------------------------------------------

async def test_a_held_market_with_no_bid_is_marked_at_zero():
    ex = SimExchange()
    ex.load_day(T0, [row()])
    await ex.place_order(ticker="M-1", side="yes", action="buy", count=100, yes_price=40)
    assert ex.equity_cents() == 100_000 - 4000 - 168 + 3800
    ex.load_day(T0 + timedelta(days=1), [row(yes_bid=0.0, yes_ask=0.05, day=1)])
    assert ex.equity_cents() == 100_000 - 4000 - 168            # the position is worth nothing


async def test_a_new_position_with_no_bid_is_marked_at_zero_not_at_the_ask():
    ex = SimExchange()
    ex.load_day(T0, [row(yes_bid=0.0, yes_ask=0.05)])
    await ex.place_order(ticker="M-1", side="yes", action="buy", count=10, yes_price=5)
    assert (await ex.get_balance())["portfolio_value"] == 0


async def test_adding_to_a_position_and_selling_part_of_it_keeps_the_books_whole():
    ex = SimExchange()
    ex.load_day(T0, [row()])
    await ex.place_order(ticker="M-1", side="yes", action="buy", count=10, yes_price=40)   # 400 + 17
    await ex.place_order(ticker="M-1", side="yes", action="buy", count=10, yes_price=40)   # 400 + 17
    assert ex.positions["M-1"] == {**ex.positions["M-1"], "count": 20, "cost_cents": 800, "fee_cents": 34}
    ex.load_day(T0 + timedelta(days=1), [row(yes_bid=0.50, yes_ask=0.52, day=1)])
    await ex.place_order(ticker="M-1", side="yes", action="sell", count=5, yes_price=50)   # 250 - 9
    pos = ex.positions["M-1"]
    assert (pos["count"], pos["cost_cents"]) == (15, 600)
    assert ex.cash_cents == 100_000 - 834 + 241
    (sold,) = ex.closed
    assert sold["count"] == 5 and sold["proceeds"] == 2.50
    ex.load_day(T0 + timedelta(days=5), [])
    ex.settle({"M-1": outcome(1.0)})
    assert ex.positions == {}
    # Every cent is accounted for: closed P&L equals the change in cash.
    assert round(sum(t["pnl"] for t in ex.closed) * 100) == ex.cash_cents - 100_000
    assert ex.cash_cents == 100_000 - 834 + 241 + 1500


async def test_an_overnight_fall_counts_against_the_daily_loss_limit():
    def big(market):
        return {"side": "yes", "est_prob": 0.9, "count": 100000}

    held = [f"M-{i}" for i in range(3)]
    day0 = [row(t, 0.48, 0.49) for t in held]
    day1 = [row(t, 0.30, 0.31, day=1) for t in held] + [row("NEW", 0.48, 0.49, day=1)]
    seen = []
    result = await replay([(T0, day0), (T0 + timedelta(days=1), day1)], big, {}, on_day=seen.append)
    assert not seen[0]["halted"] and len(seen[0]["bought"]) == 3
    assert seen[1]["halted"] and any("DAILY_LOSS" in r for r in seen[1]["reasons"])
    assert seen[1]["bought"] == [] and "NEW" not in {e["ticker"] for e in result.entries}


async def test_duplicate_rows_for_a_ticker_show_decide_the_row_that_fills():
    asks = []

    def cheap_only(market):
        asks.append(market["yes_ask"])
        return {"side": "yes", "est_prob": 0.6} if market["yes_ask"] < 0.30 else None

    result = await replay([(T0, [row(yes_bid=0.18, yes_ask=0.20), row(yes_bid=0.78, yes_ask=0.80)])],
                          cheap_only, {})
    assert asks == [0.80] and result.entries == []


async def test_historical_entries_use_the_snapshot_clock():
    before = datetime(2001, 1, 1, 12, tzinfo=timezone.utc)
    close = before + timedelta(minutes=1)
    historical = row(ts=before.isoformat(), close=close.isoformat())
    result = await replay([(before, [historical])], buy_yes, {})
    assert [e["ticker"] for e in result.entries] == ["M-1"]
    ex = SimExchange()
    ex.load_day(close, [historical])
    assert (await ex.get_market("M-1"))["market"]["status"] == "closed"
    with pytest.raises(KalshiAPIError):
        await ex.place_order(ticker="M-1", side="yes", action="buy", count=1, yes_price=40)
    assert not ex.positions and ex.cash_cents == 100_000


async def test_a_row_whose_close_time_has_passed_is_not_bought():
    stale = {**row(), "close": (T0 - timedelta(hours=1)).isoformat()}
    unreadable = {**row("M-2"), "close": ""}
    result = await replay([(T0, [stale, unreadable])], buy_yes, {})
    assert [e["ticker"] for e in result.entries] == ["M-2"]


async def test_entries_record_the_fill_price_not_the_limit():
    def generous(market):
        return {"side": "yes", "est_prob": 0.7, "price": 0.60}

    result = await replay([(T0, [row()])], generous, {})
    assert result.entries[0]["price"] == pytest.approx(0.40)


async def test_drawdown_counts_the_starting_cash_and_the_final_settlement():
    result = await replay([(T0, [row()])], buy_yes, {"M-1": outcome(0.0)})
    assert result.equity_curve[0] == ("start", 1000.0)
    assert result.equity_curve[-1] == ("final", pytest.approx(995.83))
    assert summarize(result)["max_drawdown_pct"] == 0.4


def test_backtest_report_always_includes_the_outcomes_it_just_fetched(small_corpus, monkeypatch):
    folder, strategy = small_corpus
    monkeypatch.setattr(commands, "MAX_OUTCOME_PASSES", 1)      # the fetch happens on the last pass

    async def fake_fetch(tickers):
        return {t: outcome(0.0, day=2) for t in tickers}

    monkeypatch.setattr(commands, "_fetch", fake_fetch)
    lines = []
    commands.run_backtest(str(strategy), corpus_dir=str(folder), out=lines.append, log=lambda m: None)
    assert "settled 1   still open 0" in "\n".join(lines)
    again = []
    commands.run_backtest(str(strategy), corpus_dir=str(folder), fetch=False,
                          out=again.append, log=lambda m: None)
    assert again == lines                                   # a second run prints the same report


def test_damaged_outcome_cache_lines_are_dropped(tmp_path):
    path = tmp_path / "outcomes.jsonl"
    good = {"ticker": "A", **outcome(1.0)}
    path.write_text("\n".join([
        json.dumps(good), "{not json", json.dumps({"ticker": "B", "yes_value": 5, "settled_ts": "x"}),
        json.dumps({"ticker": "C"}), "", json.dumps({"ticker": "", **outcome(1.0)}),
    ]) + "\n")
    assert outcomes_mod.load_outcomes(path) == {"A": outcome(1.0)}


async def test_rule_cannot_rewrite_the_exchange_book_or_see_outcome_columns():
    original = row(features={"lag": 2}, result="yes", yes_value=1.0, settled_ts="2030-01-02")
    visible = []

    def edit(market):
        visible.extend(market)
        market["yes_ask"] = 0.05
        market["features"]["lag"] = 99
        return {"side": "yes", "est_prob": 0.7}

    result = await replay([(T0, [original])], edit)
    assert original["yes_ask"] == 0.40 and original["features"] == {"lag": 2}
    assert not {"result", "yes_value", "settled_ts"}.intersection(visible)
    assert result.entries[0]["price"] == 0.40


async def test_an_observer_cannot_rewrite_entries_or_scores():
    def edit(day):
        for entry in day["bought"]:
            entry.update(est_prob=0.01, price=0.01)
        for trade in day["settled"]:
            trade.update(pnl=1000)

    result = await replay([(T0, [row()]), (T0 + timedelta(days=1), [])],
                          buy_yes, {"M-1": outcome(1.0, day=1)}, on_day=edit)
    assert result.entries[0]["price"] == 0.40
    assert result.trades[0]["est_prob"] == 0.6 and result.trades[0]["pnl"] < 10


@pytest.mark.parametrize("offset", [0, -1])
async def test_day_cannot_reuse_or_reverse_time(offset):
    with pytest.raises(ValueError, match="chronological"):
        await replay([(T0, []), (T0 + timedelta(days=offset), [])], buy_yes)


def test_score_once_in_order_even_when_new_outcomes_trigger_replay(small_corpus, monkeypatch):
    folder, strategy = small_corpus
    calls = []
    scratch = {}

    def decide(market):
        key = market["ts"], market["ticker"]
        calls.append(key)
        # A model may reuse the same mutable output object for several decisions.
        scratch.update(side="yes" if len(calls) == 1 else "no", est_prob=0.60)
        return scratch if market["ticker"].startswith("BUY") else None

    async def fetch(tickers):
        return {"BUY-1": outcome(1, day=2)}

    monkeypatch.setattr(commands, "load_decide", lambda _: decide)
    monkeypatch.setattr(commands, "_fetch", fetch)
    lines = []
    commands.run_backtest(str(strategy), corpus_dir=str(folder), as_json=True,
                          out=lines.append, log=lambda m: None)
    assert calls == [(row(day=d)["ts"], ticker)
                     for d in range(3) for ticker in ("BUY-1", "SKIP-1")]
    data = json.loads(lines[0])
    assert data["trades"][0]["side"] == "yes"
    assert data["summary"]["strategy_calls"] == 6


def test_use_the_last_duplicate_only_and_keep_the_real_price(tmp_path, monkeypatch):
    calls = []

    def decide(market):
        calls.append(market["yes_ask"])
        market["yes_ask"] = 0.05
        return buy_yes(market)

    monkeypatch.setattr(commands, "load_decide", lambda _: decide)
    write_day(tmp_path, 0, [row(yes_ask=0.20), row(yes_ask=0.45)])
    lines = []
    commands.run_backtest("ignored", corpus_dir=str(tmp_path), fetch=False, as_json=True,
                          out=lines.append, log=lambda m: None)
    assert calls == [0.45]
    assert json.loads(lines[0])["open"][0]["cost"] == 4.5


def test_backtest_rejects_mixed_or_reversed_observation_times(tmp_path):
    path = write_day(tmp_path, 0, [row(), row("NEW", day=1)])
    with pytest.raises(ValueError, match="timestamp"):
        commands.prefilter([path], buy_yes)
    one = write_day(tmp_path, 0, [row(day=1)])
    two = write_day(tmp_path, 1, [row(day=0)])
    with pytest.raises(ValueError, match="chronological"):
        commands.prefilter([one, two], buy_yes)


def test_backtest_json_from_an_unconfigured_clone_is_machine_readable(small_corpus):
    import os
    import subprocess
    import sys

    folder, strategy = small_corpus
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-B", "-m", "kalshi_toolbox.cli", "backtest", "--no-fetch",
         "--strategy", str(strategy), "--corpus", str(folder), "--json"],
        env={"PATH": os.defpath, "HOME": str(folder), "PYTHON_DOTENV_DISABLED": "1"},
        cwd=root, timeout=30, text=True, capture_output=True,
    )
    assert result.returncode == 0
    assert json.loads(result.stdout)["summary"]["snapshots"] == 3
    assert "Configuration validation error" not in result.stderr


def test_pair_of_rules_keeps_names_and_accounting_independent(small_corpus, monkeypatch):
    folder, strategy = small_corpus
    calls = []
    def load(name):
        def decide(market):
            calls.append((name, market["ts"], market["ticker"]))
            if market["ticker"] == "BUY-1":
                return {"side": "yes" if name == "left" else "no", "est_prob": .65}
        return decide

    fetches = []
    async def fetch(names):
        fetches.append(names)
        return {"BUY-1": outcome(1.0, day=2)}

    monkeypatch.setattr(commands, "_fetch", fetch)
    monkeypatch.setattr(commands, "load_decide", load)
    lines = []
    assert commands.run_backtest("left", compare="right", corpus_dir=str(folder),
                                 as_json=True, out=lines.append, log=lambda m: None) == 0
    pair = json.loads(lines[0])
    assert len(calls) == len(set(calls)) == 12
    assert fetches == [["BUY-1"]]
    assert pair["summary"]["closed_pnl"] == 5.83
    assert pair["comparison"]["summary"]["closed_pnl"] == -6.37
    assert pair["difference"] == 12.20
    assert pair["source"] == "corpus"
    assert pair["comparison"]["summary"]["strategy_calls"] == 6
    assert pair["summary"]["start_cash"] == pair["comparison"]["summary"]["start_cash"]


def test_unsettled_or_unreadable_comparisons_withhold_difference(small_corpus):
    folder, strategy = small_corpus
    for gap in (False, True):
        if gap:
            outcomes_mod.save_outcomes(folder / "outcomes.jsonl", {"BUY-1": outcome(1.0, day=2)})
            (folder / "markets_20300104.jsonl.gz").write_bytes(b"corrupt")
        lines = []
        commands.run_backtest(str(strategy), compare=str(strategy), corpus_dir=str(folder),
                              fetch=False, as_json=True, out=lines.append, log=lambda m: None)
        result = json.loads(lines[0])
        assert result["difference"] is None
        assert result["summary"]["last_snapshot"] == "markets_20300103.jsonl.gz"
        assert result["summary"]["unreadable_snapshots"] == int(gap)


def test_no_usable_files_cannot_masquerade_as_a_zero_return(tmp_path, small_corpus):
    _, strategy = small_corpus
    (tmp_path / "markets_20300101.jsonl.gz").write_bytes(b"incomplete")
    lines, notes = [], []
    assert commands.run_backtest(str(strategy), corpus_dir=str(tmp_path), fetch=False,
                                 out=lines.append, log=notes.append) == 1
    assert "No readable snapshots" in notes[-1] and not lines


def test_demo_custom_strategy_has_no_exchange_calls_and_ignores_cached_outcomes(small_corpus, monkeypatch):
    folder, strategy = small_corpus
    def no_network(*args):
        pytest.fail("demo tried to load real data")
    monkeypatch.setattr(commands, "_fetch", no_network)
    monkeypatch.setattr(outcomes_mod, "load_outcomes", no_network)
    monkeypatch.setattr(corpus, "corpus_files", no_network)
    monkeypatch.chdir(folder)
    other = Path(__file__).resolve().parents[1] / "examples" / "07_backtest_strategy.py"

    def run(seed):
        lines = []
        assert commands.run_backtest(str(other), demo=True, seed=seed, compare=str(strategy),
                                     as_json=True, out=lines.append, log=lambda m: None) == 0
        return json.loads(lines[0])
    data = run(4)
    assert data["source"] == "fictional" and data["seed"] == 4
    assert data["summary"]["strategy_calls"] > data["summary"]["fills"] > 0
    assert data["comparison"]["summary"]["fills"] == 0
    assert data == run(4) and data != run(5)
    assert not (folder / "data").exists()


def test_demo_flag_is_explicit_and_comparable():
    parser = build_parser()
    bt = parser.parse_args(["backtest", "--strategy", "a.py", "--demo", "--seed", "3",
                            "--compare", "b.py"])
    assert bt.demo and bt.seed == 3 and bt.compare == "b.py"


@pytest.mark.parametrize("change", [
    {"demo": True, "corpus_dir": "private"}, {"demo": True, "outcomes_path": "private"},
    {"demo": True, "start": "20300101"}, {"demo": True, "end": "20300102"},
    {"seed": 2}, {"max_orders_per_day": 0}, {"cash": float("nan")}, {"cash": 0},
    {"count": 0}, {"cash": -1}, {"max_orders_per_day": 1.1},
])
def test_invalid_backtest_setup_stops_before_loading_code(change, monkeypatch):
    monkeypatch.setattr(commands, "load_decide", lambda _: pytest.fail("loaded strategy"))
    logs = []
    assert commands.run_backtest("untrusted", log=logs.append, **change) == 2
    assert logs


@pytest.mark.parametrize("contents", [[], ["wrong shape"], [{"ts": 12345}], [None]])
def test_unusable_snapshot_files_count_as_gaps(tmp_path, contents, small_corpus):
    _, strategy = small_corpus
    write_day(tmp_path, 0, contents)
    write_day(tmp_path, 1, [row("BUY-A", day=1)])
    lines = []
    assert commands.run_backtest(str(strategy), corpus_dir=str(tmp_path), fetch=False,
                                 as_json=True, out=lines.append, log=lambda _: None) == 0
    summary = json.loads(lines[0])["summary"]
    assert summary["unreadable_snapshots"] == 1 and summary["snapshots"] == 1


def test_changed_python_source_with_same_time_and_size_is_not_a_stale_cached_signal(tmp_path):
    import os

    local = tmp_path / "rule.py"
    source = 'def decide(m):\n    return {"side": "yes", "est_prob": 0.6}\n'
    local.write_text(source)
    import py_compile
    py_compile.compile(str(local), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    stamp = local.stat()
    assert commands.load_decide(str(local))({})["est_prob"] == 0.6
    local.write_text(source.replace("0.6", "0.8"))
    os.utime(local, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert commands.load_decide(str(local))({})["est_prob"] == 0.8


async def test_simulated_ioc_preserves_a_supplied_limit_and_mirrors_the_v2_receipt():
    ex = SimExchange()
    ex.load_day(T0, [row()])
    for side, action, limit in (("yes", "buy", 39), ("no", "buy", 61)):
        response = await ex.place_order(
            ticker="M-1", side=side, action=action, count=3, type_="market",
            client_order_id="CALL-" + side, **{side + "_price": limit},
        )
        assert response["order"]["client_order_id"] == "CALL-" + side
        assert response["fill_count"] == response["remaining_count"] == "0.00"
        assert "average_fill_price" not in response and not ex.positions
    response = await ex.place_order(
        ticker="M-1", side="no", action="buy", count=3, type_="market", no_price=70,
        client_order_id="CALL-3",
    )
    assert response["fill_count"] == "3.00" and response["average_fill_price"] == "0.3800"
    assert response["ts_ms"] == int(T0.timestamp() * 1000)
    refused = await ex.place_order(
        ticker="M-1", side="no", action="sell", count=3, type_="market", no_price=61,
    )
    assert refused["fill_count"] == "0.00" and ex.positions["M-1"]["count"] == 3
