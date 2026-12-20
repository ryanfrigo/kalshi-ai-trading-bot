"""kalshi_toolbox/jobs/decide.py make_decision_for_market: the buy path behind `cli.py run`.

Mocks only: DB, LLM client and Kalshi client are fakes, the position-limit and cash-reserve
checks are patched, nothing touches the network. The Kalshi fake raises if place_order is
ever called: this job must only *create* a Position; execute.py places the order.

Strict xfails mark real defects; each reason carries a dollar example.
"""
import asyncio
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.jobs import decide
from kalshi_toolbox.jobs.decide import (
    _calculate_dynamic_quantity, estimate_market_volatility, make_decision_for_market)
from kalshi_toolbox.utils.database import Market, Position

T = settings.trading
LIMITS = "kalshi_toolbox.utils.position_limits.check_can_add_position"
CASH = "kalshi_toolbox.utils.cash_reserves.check_can_trade_with_cash_reserves"


def _market(yes=0.60, no=0.40, volume=600, days=3.0, category="Politics", mid="KXT-1"):
    # volume 600: above the AI (200) and edge (500) minimums, below the news-search
    # threshold (1000), so no sentiment/news client is ever constructed.
    return Market(market_id=mid, title="Will X happen?", yes_price=yes, no_price=no,
                  volume=volume, expiration_ts=int(time.time() + days * 86400),
                  category=category, status="active", last_updated=datetime.now())


def _decision(side="YES", conf=0.85, action="BUY", limit=60):
    return SimpleNamespace(action=action, side=side, confidence=conf, limit_price=limit,
                           reasoning="because")


class Db:
    def __init__(self, daily_cost=0.0, recent=False, count=0):
        self.get_daily_ai_cost = AsyncMock(return_value=daily_cost)
        self.was_recently_analyzed = AsyncMock(return_value=recent)
        self.get_market_analysis_count_today = AsyncMock(return_value=count)
        self.record_market_analysis = AsyncMock()
        self.upsert_daily_cost = AsyncMock()


class Kalshi:
    def __init__(self, balance_cents=100_000):
        self.get_balance = AsyncMock(return_value={"balance": balance_cents})
        self.get_market = AsyncMock(return_value={"market": {"rules": "r"}})
        self.place_order = AsyncMock(side_effect=AssertionError("decide.py must not place orders"))
        self.cancel_order = AsyncMock(side_effect=AssertionError("decide.py must not cancel"))


def _xai(decision):
    return SimpleNamespace(get_trading_decision=AsyncMock(return_value=decision),
                           search=AsyncMock(return_value="news"))


class LimitsManager:
    """Stands in for PositionLimitsManager on the 'even the smallest size fails' branch."""
    open_positions, max_positions = 0, 10

    def __init__(self, *a):
        pass

    async def _get_position_count(self):
        return LimitsManager.open_positions


def _run(market, decision, db=None, kalshi=None, limits=(True, "ok"), cash=(True, "ok")):
    db, kalshi, xai = db or Db(), kalshi or Kalshi(), _xai(decision)
    LimitsManager.open_positions = 0
    with patch(LIMITS, AsyncMock(side_effect=limits if callable(limits) else None,
                                 return_value=None if callable(limits) else limits)), \
         patch(CASH, AsyncMock(return_value=cash)), \
         patch("kalshi_toolbox.utils.position_limits.PositionLimitsManager", LimitsManager):
        pos = asyncio.run(make_decision_for_market(market, db, xai, kalshi))
    kalshi.place_order.assert_not_awaited()
    kalshi.cancel_order.assert_not_awaited()
    return pos, db, xai, kalshi


def _actions(db):
    return [c.args[1] for c in db.record_market_analysis.await_args_list]


# ---- cost / dedupe / volume / category gates -------------------------------------
@pytest.mark.parametrize("db", [
    Db(daily_cost=T.daily_ai_budget),
    Db(daily_cost=T.daily_ai_budget + 1),
    Db(recent=True),
    Db(count=T.max_analyses_per_market_per_day),
])
def test_budget_and_dedupe_gates_stop_before_any_spend(db):
    pos, db, xai, kalshi = _run(_market(), _decision(), db=db)
    assert pos is None
    xai.get_trading_decision.assert_not_awaited()
    kalshi.get_balance.assert_not_awaited()


def test_just_under_budget_and_count_still_proceeds():
    db = Db(daily_cost=T.daily_ai_budget - 0.01, count=T.max_analyses_per_market_per_day - 1)
    pos, *_ = _run(_market(), _decision(), db=db)
    assert pos is not None


def test_volume_below_ai_threshold_is_skipped_at_the_boundary():
    below = _market(volume=int(T.min_volume_for_ai_analysis) - 1)
    pos, _, xai, _ = _run(below, _decision())
    assert pos is None and xai.get_trading_decision.await_count == 0


def test_position_rationale_is_the_models_reasoning():
    pos, *_ = _run(_market(), _decision())
    assert pos is not None and pos.rationale == "because"


def test_position_rationale_falls_back_when_the_model_gives_none():
    d = _decision()
    d.reasoning = None
    pos, *_ = _run(_market(), d)
    assert pos is not None and pos.rationale == "No reasoning provided by LLM."


def test_excluded_category_is_skipped_case_insensitively(monkeypatch):
    monkeypatch.setattr(T, "exclude_low_liquidity_categories", ["Sports"])
    pos, _, xai, _ = _run(_market(category="SPORTS"), _decision())
    assert pos is None and xai.get_trading_decision.await_count == 0


# ---- standard LLM path -----------------------------------------------------------
def test_buy_yes_creates_a_yes_position_at_the_yes_price_and_never_orders():
    m = _market(yes=0.60, no=0.40)
    pos, db, *_ = _run(m, _decision("YES", 0.85))
    assert isinstance(pos, Position)
    assert (pos.side, pos.entry_price, pos.live) == ("YES", 0.60, False)
    assert pos.quantity > 0 and pos.confidence == 0.85


def test_buy_no_is_priced_at_the_no_price_not_the_yes_price():
    m = _market(yes=0.60, no=0.40)
    pos, *_ = _run(m, _decision("NO", 0.85))
    assert (pos.side, pos.entry_price) == ("NO", 0.40)


@pytest.mark.parametrize("side,yes,no,conf", [
    ("YES", 0.60, 0.40, 0.85), ("NO", 0.60, 0.40, 0.85), ("NO", 0.15, 0.85, 0.95)])
def test_stop_and_take_profit_sit_around_the_held_contracts_own_price(side, yes, no, conf):
    # 66d565a: for BOTH sides entry is the held contract's own price, stop below, target above.
    pos, *_ = _run(_market(yes=yes, no=no), _decision(side, conf, limit=85))
    assert 0.01 <= pos.stop_loss_price < pos.entry_price < pos.take_profit_price <= 0.99
    assert pos.max_hold_hours >= 6


def test_non_buy_and_missing_decisions_create_nothing():
    for d in (_decision(action="SKIP"), _decision(action="HOLD")):
        pos, *_ = _run(_market(), d)
        assert pos is None
    pos, db, *_ = _run(_market(), None)
    assert pos is None and "SKIP" in _actions(db)


def test_confidence_below_minimum_to_trade_creates_nothing():
    pos, *_ = _run(_market(yes=0.10, no=0.90), _decision("YES", T.min_confidence_to_trade - 0.01))
    assert pos is None


def test_edge_filter_rejects_thin_edge_low_volume_and_far_expiry():
    pos, db, *_ = _run(_market(yes=0.84, no=0.16), _decision("YES", 0.85, limit=84))   # 1c edge
    assert pos is None and "EDGE_FILTERED" in _actions(db)
    pos, db, *_ = _run(_market(volume=300), _decision("YES", 0.85))          # < min_volume 500
    assert pos is None and "EDGE_FILTERED" in _actions(db)
    far = _market(days=T.max_time_to_expiry_days + 5)
    pos, db, *_ = _run(far, _decision("YES", 0.85))
    assert pos is None and "EDGE_FILTERED" in _actions(db)


def test_buy_is_refused_when_confidence_is_below_the_price_paid():
    pos, *_ = _run(_market(yes=0.80, no=0.20), _decision("YES", 0.50))
    assert pos is None


def test_no_buy_is_refused_when_confidence_is_below_the_no_price():
    pos, *_ = _run(_market(yes=0.30, no=0.70), _decision("NO", 0.45))
    assert pos is None


# ---- position limits and cash reserves -------------------------------------------
def test_limits_exceeded_at_every_size_records_and_returns_none():
    pos, db, *_ = _run(_market(), _decision(), limits=(False, "too big"), db=Db())
    assert pos is None and "POSITION_LIMITS" in _actions(db)
    reasons = [c.args[4] for c in db.record_market_analysis.await_args_list if c.args[1] == "POSITION_LIMITS"]
    assert reasons == ["Position size limit exceeded"]


def test_position_count_at_max_is_reported_as_such():
    db = Db()
    with patch.object(LimitsManager, "open_positions", 10):
        async def go():
            return await make_decision_for_market(_market(), db, _xai(_decision()), Kalshi())
        with patch(LIMITS, AsyncMock(return_value=(False, "n"))), \
             patch(CASH, AsyncMock(return_value=(True, "ok"))), \
             patch("kalshi_toolbox.utils.position_limits.PositionLimitsManager", LimitsManager):
            LimitsManager.open_positions = 10
            assert asyncio.run(go()) is None
    reasons = [c.args[4] for c in db.record_market_analysis.await_args_list if c.args[1] == "POSITION_LIMITS"]
    assert reasons == ["Position count limit reached"]


def test_limits_reduce_the_size_until_it_fits():
    calls = []

    async def fit_only_when_small(value, *_):
        calls.append(value)
        return (len(calls) >= 3, "x")          # 1st (full) and 2nd (80%) rejected, 3rd (60%) ok

    m = _market()
    full = _calculate_dynamic_quantity(1000.0, 0.60, 0.85 - 0.60)
    pos, *_ = _run(m, _decision(), limits=fit_only_when_small)
    assert 0 < pos.quantity < full
    assert pos.quantity == int(full * 0.60 * 0.60 / 0.60)    # 60% of the original value


def test_small_order_that_no_limit_check_accepts_is_not_created():
    kalshi = Kalshi(balance_cents=4_000)
    assert _calculate_dynamic_quantity(40.0, 0.60, 0.25) == 2           # precondition
    pos, db, *_ = _run(_market(), _decision("YES", 0.85), kalshi=kalshi, limits=(False, "max positions"))
    assert pos is None and "POSITION_LIMITS" in _actions(db)


def test_insufficient_cash_reserve_records_and_returns_none():
    pos, db, *_ = _run(_market(), _decision(), cash=(False, "reserve"))
    assert pos is None and "CASH_RESERVES" in _actions(db)


def test_exception_inside_the_job_is_swallowed_and_recorded_as_error():
    db = Db()
    db.get_daily_ai_cost = AsyncMock(side_effect=RuntimeError("db down"))
    pos, db, *_ = _run(_market(), _decision(), db=db)
    assert pos is None and _actions(db) == ["ERROR"]


# ---- high-confidence near-expiry branch ------------------------------------------
def _near(yes=0.92, no=0.08, hours=6.0):
    m = _market(yes=yes, no=no, days=hours / 24)
    return m


@pytest.mark.parametrize("action", ["SKIP", "SELL", "HOLD", "", None])
def test_near_expiry_never_turns_a_non_buy_into_an_entry(action):
    decision = _decision("YES", 0.99, action=action)
    decision.limit_price = 99
    pos, db, xai, _ = _run(_near(), decision)
    assert pos is None
    assert "BUY" not in _actions(db)
    xai.get_trading_decision.assert_awaited_once()


@pytest.mark.parametrize("market,side,ceiling", [
    (_near(), "YES", 91), (_market(), "YES", 59), (_market(), "NO", 39),
    (_market(yes=0.6001), "YES", 60), (_market(), "BAD", 65),
    (_market(), "YES", True), (_market(), "NO", 61.5),
    (_market(), "YES", None), (_near(), "YES", 100),
])
def test_entry_respects_the_chosen_side_and_maximum_whole_cent_price(market, side, ceiling):
    decision = _decision(side, 0.98)
    decision.limit_price = ceiling
    pos, db, xai, _ = _run(market, decision)
    assert pos is None and "BUY" not in _actions(db)
    xai.get_trading_decision.assert_awaited_once()


@pytest.mark.parametrize("market", [_near(), _market()])
def test_sizing_data_stays_with_the_local_strategy(market):
    _, _, xai, _ = _run(market, _decision("YES", 0.99))
    assert xai.get_trading_decision.await_count
    for call in xai.get_trading_decision.await_args_list:
        assert call.kwargs["portfolio_data"] == {}
        assert call.kwargs["market_data"]["rules"] == "r"


def test_high_confidence_yes_is_priced_at_the_yes_price_with_3_percent_sizing():
    m = _near(yes=0.92)
    pos, db, xai, _ = _run(m, _decision("YES", 0.96, limit=92))
    assert (pos.side, pos.entry_price, pos.live) == ("YES", 0.92, False)
    # $1000 balance: 3% x (1 + 0.04) = $31.20 -> 33 contracts at 0.92
    assert pos.quantity == 33
    assert "BUY" in _actions(db)
    assert xai.get_trading_decision.await_count == 1        # no second LLM call


def test_high_confidence_branch_cannot_create_a_no_position_at_the_yes_price():
    m = _near(yes=0.92, no=0.08)
    pos, *_ = _run(m, _decision("NO", 0.96))               # LLM says NO with 96%
    # the branch only accepts YES; the standard path then prices NO at the NO price
    assert pos is None or (pos.side == "NO" and pos.entry_price == 0.08)


def test_high_confidence_below_threshold_falls_through_to_standard_path():
    m = _near(yes=0.92)
    pos, _, xai, _ = _run(m, _decision("YES", T.high_confidence_threshold - 0.01, limit=92))
    assert xai.get_trading_decision.await_count == 2        # HC probe, then the standard call


def test_near_expiry_branch_needs_the_market_odds_and_the_window():
    pos, _, xai, _ = _run(_near(yes=T.high_confidence_market_odds - 0.05, no=0.15), _decision("YES", 0.96, limit=92))
    assert xai.get_trading_decision.await_count == 1        # went straight to standard
    far = _market(yes=0.92, no=0.08, days=(T.high_confidence_expiry_hours + 24) / 24)
    _, _, xai, _ = _run(far, _decision("YES", 0.96, limit=92))
    assert xai.get_trading_decision.await_count == 1


def test_high_confidence_branch_honours_position_limits():
    pos, db, xai, _ = _run(_near(yes=0.92), _decision("YES", 0.96, limit=92), limits=(False, "max positions"))
    assert pos is None and "POSITION_LIMITS" in _actions(db)
    assert xai.get_trading_decision.await_count == 1


def test_high_confidence_branch_honours_cash_reserves():
    pos, db, *_ = _run(_near(yes=0.92), _decision("YES", 0.96, limit=92), cash=(False, "reserve"))
    assert pos is None and "CASH_RESERVES" in _actions(db)


def test_high_confidence_branch_refuses_confidence_at_or_below_the_yes_price():
    pos, db, *_ = _run(_near(yes=0.97, no=0.03), _decision("YES", 0.96, limit=97))
    assert pos is None and "EDGE_FILTERED" in _actions(db)


@pytest.mark.parametrize("details", [
    {}, {"rules_primary": ""}, {"rules": " ", "rules_secondary": "fragment"},
    {"rules_primary": "x" * 4001}, {"rules_primary": "r", "rules_secondary": 42},
    {"rules_primary": "r", "status": "settled"},
    {"ticker": "OTHER", "rules_primary": "wrong contract"},
])
def test_no_spend_on_missing_or_mismatched_rules(details):
    client = Kalshi()
    client.get_market.return_value = {"market": details}
    pos, _, xai, _ = _run(_near(), _decision("YES", 0.99, limit=92), kalshi=client)
    assert pos is None
    xai.get_trading_decision.assert_not_awaited()


def test_primary_and_secondary_rules_follow_the_same_question():
    client = Kalshi()
    client.get_market.return_value = {"market": {
        "ticker": "KXT-1", "rules_primary": "primary", "rules_secondary": "secondary"
    }}
    pos, _, xai, _ = _run(_market(), _decision(), kalshi=client)
    assert pos is not None
    args = xai.get_trading_decision.await_args.kwargs
    assert args["market_data"]["rules"] == "primary\nsecondary"
    assert args["portfolio_data"] == {}


@pytest.mark.parametrize("spent", [float("nan"), float("inf"), -1, True, None])
def test_invalid_database_cost_never_starts_a_call(spent):
    proposal, _, model, _ = _run(_market(), _decision(), db=Db(daily_cost=spent))
    assert proposal is None
    model.get_trading_decision.assert_not_awaited()


def test_expired_market_does_not_create_a_position():
    m = _market(yes=0.95, no=0.05, days=-2 / 24)
    pos, _, model, _ = _run(m, _decision("YES", 0.97, limit=95))
    assert pos is None
    model.get_trading_decision.assert_not_awaited()


# ---- sizing ----------------------------------------------------------------------
def test_sizing_is_three_percent_scaled_by_confidence_delta():
    assert _calculate_dynamic_quantity(1000.0, 0.50, 0.0) == 60            # $30 / 0.50
    assert _calculate_dynamic_quantity(1000.0, 0.50, 0.30) == 78           # $39 / 0.50


def test_sizing_is_hard_capped_at_ten_percent_of_balance(monkeypatch):
    monkeypatch.setattr(T, "position_size_multiplier", 50.0)               # absurd scaler
    q = _calculate_dynamic_quantity(1000.0, 0.50, 0.40)
    assert q == 200 and q * 0.50 <= 1000 * T.max_position_size_pct / 100   # exactly $100


def test_sizing_degenerate_inputs_never_go_negative():
    assert _calculate_dynamic_quantity(1000.0, 0.0, 0.2) == 0
    assert _calculate_dynamic_quantity(1000.0, -0.5, 0.2) == 0
    assert _calculate_dynamic_quantity(1000.0, 0.50, -1.0) == 0           # scaler 0
    assert _calculate_dynamic_quantity(0.0, 0.50, 0.3) == 0


def test_zero_quantity_creates_no_position():
    pos, *_ = _run(_market(), _decision(), kalshi=Kalshi(balance_cents=0))
    assert pos is None


# ---- helpers ---------------------------------------------------------------------
def test_volatility_of_a_fifty_cent_market_is_high():
    m = _market(yes=0.50, no=0.50, volume=900, days=7.0)
    assert estimate_market_volatility(m) >= 0.4


def test_time_to_expiry_floor_and_default():
    assert decide.get_time_to_expiry_days(_market(days=-5)) == 0.1
    assert decide.get_time_to_expiry_days(_market(days=2)) == pytest.approx(2, abs=0.01)


# ---- news search path: search result, fallbacks, per-decision cost cap ---------------
def _run_search(market, decision, search, db=None):
    db, kalshi = db or Db(), Kalshi()
    xai = SimpleNamespace(get_trading_decision=AsyncMock(return_value=decision), search=search)
    with patch(LIMITS, AsyncMock(return_value=(True, "ok"))), \
         patch(CASH, AsyncMock(return_value=(True, "ok"))), \
         patch("kalshi_toolbox.utils.position_limits.PositionLimitsManager", LimitsManager):
        pos = asyncio.run(make_decision_for_market(market, db, xai, kalshi))
    kalshi.place_order.assert_not_awaited()
    return pos, db, xai


@pytest.fixture
def no_sentiment(monkeypatch):
    # volume >= news threshold would otherwise build a SentimentAnalyzer (network)
    monkeypatch.setattr(settings.sentiment, "enabled", False)
    monkeypatch.setattr(settings, "sentiment_analysis", False, raising=False)


def test_search_result_reaches_the_llm(no_sentiment):
    search = AsyncMock(return_value="fresh news")
    pos, db, xai = _run_search(_market(volume=1500), _decision(), search)
    assert pos is not None
    search.assert_awaited_once()
    assert xai.get_trading_decision.await_args.kwargs["news_summary"] == "fresh news"


def test_low_volume_market_skips_the_search(no_sentiment):
    search = AsyncMock(return_value="fresh news")
    pos, db, xai = _run_search(_market(volume=600), _decision(), search)
    assert pos is not None
    search.assert_not_awaited()
    assert xai.get_trading_decision.await_args.kwargs["news_summary"].startswith("Low volume market")


@pytest.mark.parametrize("exc, prefix", [
    (asyncio.TimeoutError(), "Search timeout"),
    (RuntimeError("search down"), "News search unavailable"),
])
def test_search_failure_falls_back_to_market_data_only(no_sentiment, exc, prefix):
    pos, db, xai = _run_search(_market(volume=1500), _decision(), AsyncMock(side_effect=exc))
    assert pos is not None
    assert xai.get_trading_decision.await_args.kwargs["news_summary"].startswith(prefix)


def test_search_cost_over_the_per_decision_cap_skips_before_the_llm(no_sentiment, monkeypatch):
    monkeypatch.setattr(T, "max_ai_cost_per_decision", 0.01)   # search alone costs 0.02
    pos, db, xai = _run_search(_market(volume=1500), _decision(), AsyncMock(return_value="news"))
    assert pos is None
    xai.get_trading_decision.assert_not_awaited()
    last = db.record_market_analysis.await_args_list[-1].args
    assert last[1] == "SKIP" and last[-1] == "cost_limited"


def test_failed_search_costs_nothing_so_the_cap_does_not_trip(no_sentiment, monkeypatch):
    monkeypatch.setattr(T, "max_ai_cost_per_decision", 0.01)
    pos, db, xai = _run_search(_market(volume=1500), _decision(),
                               AsyncMock(side_effect=RuntimeError("down")))
    assert pos is not None
    xai.get_trading_decision.assert_awaited_once()


# ---- sentiment pipeline branch: used first, its spend booked once, fallback on failure ----
SENT = "kalshi_toolbox.data.sentiment_analyzer.SentimentAnalyzer"


def _fake_sentiment(summary="sentiment: up", cost=0.0, raises=None):
    class FakeSentiment:
        instances = []

        def __init__(self, *a, **k):
            self.total_cost = 0.0
            FakeSentiment.instances.append(self)

        async def get_market_sentiment_summary(self, title):
            self.total_cost = cost
            if raises is not None:
                raise raises
            return summary
    return FakeSentiment


@pytest.fixture
def with_sentiment(monkeypatch):
    monkeypatch.setattr(settings.sentiment, "enabled", True)


def test_sentiment_summary_is_used_and_search_is_skipped(with_sentiment):
    fake, search = _fake_sentiment(cost=0.004), AsyncMock(return_value="news")
    with patch(SENT, fake):
        pos, db, xai = _run_search(_market(volume=1500), _decision(), search)
    assert pos is not None
    search.assert_not_awaited()
    assert xai.get_trading_decision.await_args.kwargs["news_summary"] == "sentiment: up"
    db.upsert_daily_cost.assert_awaited_once_with(0.004)


@pytest.mark.parametrize("exc", [RuntimeError("feed down"), asyncio.TimeoutError()])
def test_sentiment_failure_falls_back_to_search_and_still_books_its_spend(with_sentiment, exc):
    fake, search = _fake_sentiment(cost=0.003, raises=exc), AsyncMock(return_value="news")
    with patch(SENT, fake):
        pos, db, xai = _run_search(_market(volume=1500), _decision(), search)
    assert pos is not None
    search.assert_awaited_once()
    assert xai.get_trading_decision.await_args.kwargs["news_summary"] == "news"
    db.upsert_daily_cost.assert_awaited_once_with(0.003)


def test_free_sentiment_run_books_no_spend(with_sentiment):
    with patch(SENT, _fake_sentiment(cost=0.0)):
        pos, db, xai = _run_search(_market(volume=1500), _decision(), AsyncMock(return_value="news"))
    assert pos is not None
    db.upsert_daily_cost.assert_not_awaited()


def test_sentiment_cost_counts_toward_the_per_decision_cap(with_sentiment, monkeypatch):
    monkeypatch.setattr(T, "max_ai_cost_per_decision", 0.01)
    with patch(SENT, _fake_sentiment(cost=0.05)):
        pos, db, xai = _run_search(_market(volume=1500), _decision(), AsyncMock(return_value="news"))
    assert pos is None
    xai.get_trading_decision.assert_not_awaited()
    assert db.record_market_analysis.await_args_list[-1].args[-1] == "cost_limited"


def test_low_volume_market_never_builds_the_sentiment_analyzer(with_sentiment):
    fake = _fake_sentiment()
    with patch(SENT, fake):
        pos, *_ = _run_search(_market(volume=600), _decision(), AsyncMock(return_value="news"))
    assert pos is not None and fake.instances == []


def test_time_to_expiry_is_a_week_when_missing():
    m = _market()
    for missing in (None, 0):
        m.expiration_ts = missing
        assert decide.get_time_to_expiry_days(m) == 7.0


def test_market_helpers_raise_the_real_error_instead_of_inventing_a_default():
    # These figures set stop levels on a position, so bad data must not become 7 days or 15%.
    m = _market()
    m.expiration_ts = "junk"
    with pytest.raises(TypeError):
        decide.get_time_to_expiry_days(m)
    m = _market()
    m.volume = None
    with pytest.raises(TypeError):
        decide.estimate_market_volatility(m)


@pytest.mark.parametrize("helper", ["estimate_market_volatility", "get_time_to_expiry_days"])
def test_a_helper_failure_ends_in_no_position_and_an_error_row(helper):
    with patch.object(decide, helper, side_effect=TypeError("bad field")):
        pos, db, _, _ = _run(_market(), _decision())
    assert pos is None
    assert _actions(db)[-1] == "ERROR"


@pytest.mark.parametrize("action", ["SKIP", "SELL", "BUY"])
async def test_near_expiry_with_real_parser_and_sqlite(tmp_path, monkeypatch, action):
    """Only a complete BUY may make it through the transport and the decision job."""
    import json

    import aiosqlite

    from kalshi_toolbox.clients.openrouter_client import OpenRouterClient
    from kalshi_toolbox.clients.xai_client import XAIClient
    from kalshi_toolbox.utils.database import DatabaseManager

    monkeypatch.chdir(tmp_path)
    database = DatabaseManager(str(tmp_path / "fixture.db"))
    await database.initialize()
    gateway = OpenRouterClient(api_key="test", db_manager=database)
    wrapper = XAIClient(api_key="test", db_manager=database)
    wrapper._openrouter_client = gateway
    answer = json.dumps(dict(action=action, side="YES", confidence=0.99, limit_price=92))
    sdk = AsyncMock(return_value=SimpleNamespace(
        usage=SimpleNamespace(cost=0.003, prompt_tokens=20, completion_tokens=7),
        choices=[SimpleNamespace(message=SimpleNamespace(content=answer), finish_reason="stop")],
    ))
    gateway.client.chat.completions.create = sdk
    exchange = Kalshi(balance_cents=123456)
    with patch(LIMITS, AsyncMock(return_value=(True, "ok"))), \
         patch(CASH, AsyncMock(return_value=(True, "ok"))):
        proposal = await make_decision_for_market(_near(), database, wrapper, exchange)
    await wrapper.close()
    exchange.place_order.assert_not_awaited()
    exchange.cancel_order.assert_not_awaited()
    sdk.assert_awaited_once()
    prompt = sdk.await_args.kwargs["messages"][0]["content"]
    assert "1234.56" not in prompt
    assert '"yes_reference_cents": 92.0' in prompt
    assert (proposal is not None) == (action == "BUY")
    assert await database.get_daily_ai_cost() == pytest.approx(0.003)
    async with aiosqlite.connect(database.db_path) as db:
        rows = await db.execute_fetchall("SELECT decision_action FROM market_analyses")
        assert rows == [("BUY" if action == "BUY" else "SKIP",)]
        assert await db.execute_fetchall("SELECT prompt, response FROM llm_queries") == [
            ("[withheld]", "[withheld]")
        ]
        assert await db.execute_fetchall("SELECT count(*) FROM positions") == [(0,)]
