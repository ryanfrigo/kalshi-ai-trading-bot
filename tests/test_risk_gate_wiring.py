"""place_order -> RiskGovernor wiring, and governor edge cases a halt could slip through.

HTTP is mocked; POSTs are counted. The kill switch is exercised end to end with a real
RiskGovernor on tmp_path state, so no real files or exchange are touched.
"""
import asyncio
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError, KalshiClient, KalshiOrderNotSent
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.risk import risk_governor as rg
from kalshi_toolbox.risk.risk_governor import GovernorDecision, RiskGovernor, roll_state

TICKER = "KXTEST-26OCT30"


def _client(equity_cents=100_000, positions=None, orders=None):
    """Client whose balance feeds the real governor; POSTs are recorded."""
    client = KalshiClient.__new__(KalshiClient)
    client.posts = []

    async def fake(method, path, params=None, json_data=None, **kw):
        if method == "POST":
            client.posts.append(json_data)
            return {"order_id": "abc"}
        if path.endswith("/portfolio/balance"):
            return {"balance": equity_cents, "portfolio_value": 0}
        if path.endswith("/portfolio/orders"):
            return {"orders": orders or [], "cursor": ""}
        return {"market_positions": positions or [], "cursor": ""}

    client._make_authenticated_request = fake
    return client


def _place(client, action="buy", side="yes", count=1, price=50):
    return asyncio.run(client.place_order(
        ticker=TICKER, client_order_id="cid", side=side, action=action, count=count,
        type_="limit", yes_price=price if side == "yes" else None,
        no_price=price if side == "no" else None))


def _real_governor(tmp_path, **kw):
    """Patch RiskGovernor in place_order's import so state/flag live in tmp_path."""
    real = RiskGovernor

    def factory(**kwargs):
        kwargs.update(state_path=str(tmp_path / "state.json"),
                      halt_flag_path=str(tmp_path / "HALT"))
        return real(**kwargs)

    return patch("kalshi_toolbox.risk.risk_governor.RiskGovernor", side_effect=factory)


# ---- kill switch, end to end -------------------------------------------------
def test_manual_halt_flag_blocks_buy_and_sell_with_zero_posts(tmp_path):
    (tmp_path / "HALT").write_text("operator stop")
    c = _client(positions=[{"ticker": TICKER, "position_fp": "10"}])
    with _real_governor(tmp_path):
        for action in ("buy", "sell"):
            with pytest.raises(KalshiAPIError, match="MANUAL_HALT: operator stop"):
                _place(c, action=action)
    assert c.posts == []


def test_clearing_manual_halt_lets_order_through(tmp_path):
    (tmp_path / "HALT").write_text("x")
    c = _client()
    with _real_governor(tmp_path):
        with pytest.raises(KalshiAPIError):
            _place(c)
        (tmp_path / "HALT").unlink()
        _place(c)
    assert len(c.posts) == 1


def test_corrupt_state_file_blocks_orders_and_is_left_untouched(tmp_path):
    (tmp_path / "state.json").write_text("{not json")
    c = _client()
    with _real_governor(tmp_path):
        with pytest.raises(KalshiAPIError, match="STATE_CORRUPT"):
            _place(c)
    assert c.posts == []
    assert (tmp_path / "state.json").read_text() == "{not json"


def test_real_drawdown_halt_blocks_buy(tmp_path):
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    (tmp_path / "state.json").write_text(
        f'{{"date": "{today}", "sod_equity_cents": 100000, "peak_equity_cents": 100000}}')
    c = _client(equity_cents=70_000)  # -30%: past both daily-loss and drawdown limits
    with _real_governor(tmp_path):
        with pytest.raises(KalshiAPIError, match="RISK_HALT"):
            _place(c, count=1, price=10)
    assert c.posts == []


# ---- limits actually passed to the governor ----------------------------------
def test_governor_built_with_configured_daily_loss_and_module_drawdown(tmp_path):
    seen = {}
    ok = GovernorDecision(False, [], 100_000, 100_000, 100_000)

    class Spy:
        def __init__(self, **kw):
            seen.update(kw)

        async def check(self):
            return ok

    with patch("kalshi_toolbox.risk.risk_governor.RiskGovernor", Spy), \
         patch.object(settings.trading, "max_daily_loss_pct", 3.5), \
         patch("kalshi_toolbox.config.settings.max_drawdown", 0.12):
        _place(_client())
    assert seen["max_daily_loss_pct"] == 3.5
    assert seen["max_drawdown_pct"] == pytest.approx(12.0)


# ---- position cap boundary ---------------------------------------------------
def _ok(equity):
    return GovernorDecision(False, [], equity, equity, equity)


def test_buy_cost_exactly_at_cap_passes_and_one_cent_over_blocks():
    cap_pct = settings.trading.max_position_size_pct
    equity = 100_000  # $1,000 -> cap = $1000 * pct/100
    cap_dollars = equity / 100 * cap_pct / 100
    count = 200  # $100 / 200 = 50¢, a valid per-contract limit.
    price_at_cap = int(round(cap_dollars / count * 100))  # cents per contract
    assert 1 <= price_at_cap < 99
    c = _client()
    from unittest.mock import AsyncMock
    with patch("kalshi_toolbox.risk.risk_governor.RiskGovernor.check", new=AsyncMock(return_value=_ok(equity))):
        _place(c, count=count, price=price_at_cap)
        assert len(c.posts) == 1
        with pytest.raises(KalshiAPIError, match="POSITION_CAP"):
            _place(c, count=count, price=price_at_cap + 1)
    assert len(c.posts) == 1


@pytest.mark.parametrize("side,held", [("yes", "500.00"), ("no", "-500.00")])
def test_position_cap_does_not_apply_to_sells_of_held_contracts(side, held):
    from unittest.mock import AsyncMock
    c = _client(positions=[{"ticker": TICKER, "position_fp": held}])
    with patch("kalshi_toolbox.risk.risk_governor.RiskGovernor.check", new=AsyncMock(return_value=_ok(1_000))):
        _place(c, action="sell", side=side, count=500, price=50)  # $250 vs $10 equity
    assert len(c.posts) == 1


@pytest.mark.parametrize("side", ["yes", "no"])
@pytest.mark.parametrize("held", [None, "wrong side", "499.00", "unreadable"])
def test_position_cap_applies_to_a_sell_that_opens_a_short(side, held):
    from unittest.mock import AsyncMock
    fp = {"wrong side": "-500.00" if side == "yes" else "500.00",
          "499.00": "499.00" if side == "yes" else "-499.00"}.get(held, held)
    c = _client(positions=[{"ticker": TICKER, "position_fp": fp}] if held else [])
    with patch("kalshi_toolbox.risk.risk_governor.RiskGovernor.check", new=AsyncMock(return_value=_ok(1_000))):
        with pytest.raises(KalshiOrderNotSent, match="POSITION_CAP"):
            _place(c, action="sell", side=side, count=500, price=50)
    assert c.posts == []


@pytest.mark.parametrize("side,held", [("yes", "500.00"), ("no", "-500.00")])
def test_position_cap_counts_resting_sells_against_the_holding(side, held):
    from unittest.mock import AsyncMock
    resting = {"ticker": TICKER, "status": "resting", "remaining_count_fp": "1.00",
               "outcome_side": "no" if side == "yes" else "yes"}
    c = _client(positions=[{"ticker": TICKER, "position_fp": held}], orders=[resting])
    with patch("kalshi_toolbox.risk.risk_governor.RiskGovernor.check", new=AsyncMock(return_value=_ok(1_000))):
        with pytest.raises(KalshiOrderNotSent, match="POSITION_CAP"):
            _place(c, action="sell", side=side, count=500, price=50)
        _place(c, action="sell", side=side, count=499, price=50)
    assert len(c.posts) == 1


def test_short_sale_meets_the_same_cap_boundary_as_the_equivalent_buy():
    from unittest.mock import AsyncMock
    cap = settings.trading.max_position_size_pct  # $1,000 equity: 10 * cap dollars
    at_cap = int(10 * cap / 0.50)
    for action, side in (("buy", "no"), ("sell", "yes"), ("buy", "yes"), ("sell", "no")):
        c = _client()
        with patch("kalshi_toolbox.risk.risk_governor.RiskGovernor.check",
                   new=AsyncMock(return_value=_ok(100_000))):
            _place(c, action=action, side=side, count=at_cap, price=50)
            with pytest.raises(KalshiOrderNotSent, match="POSITION_CAP"):
                _place(c, action=action, side=side, count=at_cap + 1, price=50)
        assert len(c.posts) == 1


# ---- governor unit edges -----------------------------------------------------
def test_to_dict_reports_pnl_and_percentages():
    d = rg.evaluate_risk(8_000, 10_000, 12_000, 10.0, 15.0).to_dict()
    assert d["halted"] is True
    assert d["daily_pnl_cents"] == -2_000
    assert d["daily_loss_pct"] == 20.0
    assert d["drawdown_pct"] == pytest.approx(33.33)


def test_percentages_are_zero_without_baseline():
    d = GovernorDecision(False, [], 5_000, 0, 0)
    assert d.daily_loss_pct == 0.0 and d.drawdown_pct == 0.0


def test_check_reads_equity_as_cash_plus_portfolio(tmp_path):
    class C:
        async def get_balance(self):
            return {"balance": 6_000, "portfolio_value": 4_000}

    gov = RiskGovernor(C(), str(tmp_path / "s.json"), str(tmp_path / "H"))
    assert asyncio.run(gov.current_equity_cents()) == 10_000
    assert asyncio.run(gov.check()).current_equity_cents == 10_000


def test_check_without_client_or_equity_raises(tmp_path):
    gov = RiskGovernor(None, str(tmp_path / "s.json"), str(tmp_path / "H"))
    with pytest.raises(RuntimeError):
        asyncio.run(gov.check())


def test_manual_halt_reason_listed_first_alongside_limit_breach(tmp_path):
    t = datetime(2026, 11, 2, tzinfo=timezone.utc)
    gov = RiskGovernor(None, str(tmp_path / "s.json"), str(tmp_path / "H"), clock=lambda: t)
    gov.save_state({"date": "2026-11-02", "sod_equity_cents": 10_000, "peak_equity_cents": 10_000})
    gov.trip_manual_halt("by hand")
    d = asyncio.run(gov.check(current_equity_cents=5_000))
    assert d.halted and d.reasons[0] == "MANUAL_HALT: by hand"
    assert any(r.startswith("DAILY_LOSS:") for r in d.reasons)


def test_empty_halt_flag_file_still_halts_with_default_reason(tmp_path):
    gov = RiskGovernor(None, str(tmp_path / "s.json"), str(tmp_path / "H"))
    (tmp_path / "H").write_text("")
    d = asyncio.run(gov.check(current_equity_cents=1_000))
    assert d.halted and d.reasons == ["MANUAL_HALT: manual halt flag present"]


def test_peak_never_decreases_within_a_day_even_if_equity_dips_then_recovers(tmp_path):
    t = datetime(2026, 11, 2, tzinfo=timezone.utc)
    gov = RiskGovernor(None, str(tmp_path / "s.json"), str(tmp_path / "H"), clock=lambda: t)
    for eq in (10_000, 12_000, 9_000):
        asyncio.run(gov.check(current_equity_cents=eq))
    assert gov.load_state()["peak_equity_cents"] == 12_000
    assert gov.load_state()["sod_equity_cents"] == 10_000


def test_zero_start_of_day_is_replaced_by_first_real_equity_same_day():
    state = roll_state({"date": "2026-11-02", "sod_equity_cents": 0, "peak_equity_cents": 0},
                       10_000, "2026-11-02")
    assert state["sod_equity_cents"] == 10_000


def test_zero_first_read_on_new_state_fails_closed_and_persists_nothing(tmp_path):
    gov = RiskGovernor(None, str(tmp_path / "s.json"), str(tmp_path / "H"))
    d = asyncio.run(gov.check(current_equity_cents=0))
    assert d.halted is True
    assert d.reasons[0].startswith("EQUITY_UNREADABLE")
    assert not (tmp_path / "s.json").exists()  # no baseline from a failed read


def test_zero_read_midday_does_not_overwrite_existing_baseline(tmp_path):
    t = datetime(2026, 11, 2, tzinfo=timezone.utc)
    gov = RiskGovernor(None, str(tmp_path / "s.json"), str(tmp_path / "H"), clock=lambda: t)
    asyncio.run(gov.check(current_equity_cents=10_000))
    before = (tmp_path / "s.json").read_text()
    assert asyncio.run(gov.check(current_equity_cents=0)).halted is True
    assert (tmp_path / "s.json").read_text() == before


def test_daily_loss_still_fires_after_a_zero_baseline_left_by_older_state(tmp_path):
    t = datetime(2026, 11, 2, tzinfo=timezone.utc)
    gov = RiskGovernor(None, str(tmp_path / "s.json"), str(tmp_path / "H"), clock=lambda: t)
    gov.save_state({"date": "2026-11-02", "sod_equity_cents": 0, "peak_equity_cents": 0})
    assert asyncio.run(gov.check(current_equity_cents=10_000)).halted is False
    assert any(r.startswith("DAILY_LOSS") for r in
               asyncio.run(gov.check(current_equity_cents=5_000)).reasons)


@pytest.mark.parametrize("key", ["daily", "drawdown"])
@pytest.mark.parametrize("limit", [True, False, float("nan"), float("inf"), "0.10", -1, 0, 101])
def test_invalid_configured_limits_refuse_both_directions(tmp_path, monkeypatch, key, limit):
    from kalshi_toolbox.config import settings as cfg

    monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path))
    if key == "daily":
        monkeypatch.setattr(cfg.settings.trading, "max_daily_loss_pct", limit)
    else:
        monkeypatch.setattr(cfg, "max_drawdown", limit)
    client = _client()
    for action in ("buy", "sell"):
        with pytest.raises(KalshiAPIError, match="LIMIT_INVALID"):
            _place(client, action=action)
    assert not client.posts
