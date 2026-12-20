"""End-to-end audit of the MCP server's two mutating tools, ``trade`` and ``close``.

Every test calls the real MCP tool function (``kalshi_toolbox.mcp_server.trade`` / ``close`` /
the read-only tools) with a REAL KalshiClient whose httpx client talks to an
in-memory fake exchange (``httpx.MockTransport``). Nothing leaves the process.
The full stack under test is:

    MCP tool -> toolbelt.place_guarded_order / close_position (governor, policy,
    price, cap) -> KalshiClient.place_order (risk gate) -> wire

Risk-governor state, the manual halt flag, the policy file and the decision
journal are all relative paths under ``data/runtime``; each test chdirs into
tmp_path so they live there.

Defects D1-D5 from the audit are fixed; each test that pinned one says which.
"""
from __future__ import annotations

import contextvars
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs

import httpx
import pytest

import kalshi_toolbox.mcp_server as server
from kalshi_toolbox.clients import kalshi_client as kc_mod
from kalshi_toolbox.clients.kalshi_client import KalshiAPIError, KalshiClient
from tests.market_fixtures import active_market

ORDERS = "/trade-api/v2/portfolio/events/orders"
_IN_PLACE_ORDER = contextvars.ContextVar("in_place_order", default=False)


class Exchange:
    """A fake Kalshi: balance, markets, positions, resting orders. Records every
    request. A POST that does not come from inside KalshiClient.place_order is
    recorded as a bypass."""

    def __init__(self):
        self.balance = 100_000          # cents: $1,000 cash
        self.portfolio_value = 0
        self.markets = {"T-A": active_market("T-A")}
        self.positions = {}             # ticker -> position_fp string
        self.event_positions = []
        self.resting = []
        self.posts = []
        self.bypass = []
        self.log = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        q = parse_qs(request.url.query.decode())
        self.log.append((request.method, path, request.url.query.decode()))
        if request.method != "GET":
            if not _IN_PLACE_ORDER.get():
                self.bypass.append((request.method, path))
            if request.method == "POST" and path == ORDERS:
                body = json.loads(request.content)
                self.posts.append(body)
                oid = f"O-{len(self.posts)}"
                immediate = body["time_in_force"] == "immediate_or_cancel"
                if not immediate:
                    self.resting.append({"order_id": oid, "ticker": body["ticker"],
                                         "book_side": body["side"], "status": "resting",
                                         "remaining_count_fp": body["count"]})
                return httpx.Response(201, json={
                    "order_id": oid, "client_order_id": body["client_order_id"],
                    "fill_count": "0.00", "remaining_count": "0.00" if immediate else body["count"],
                    "status": "canceled" if immediate else "resting",
                })
            return httpx.Response(405, json={"error": "fake exchange: mutation refused"})
        if path == "/trade-api/v2/portfolio/balance":
            return httpx.Response(200, json={"balance": self.balance,
                                             "portfolio_value": self.portfolio_value})
        if path == "/trade-api/v2/portfolio/positions":
            t = q.get("ticker", [None])[0]
            rows = [{"ticker": k, "position_fp": v} for k, v in self.positions.items()
                    if t is None or k == t]
            return httpx.Response(200, json={"market_positions": rows, "event_positions": self.event_positions,
                                             "cursor": ""})
        if path.startswith("/trade-api/v2/markets/"):
            t = path.rsplit("/", 1)[-1]
            if t not in self.markets:
                return httpx.Response(404, json={"error": "market not found"})
            return httpx.Response(200, json={"market": {"ticker": t, **self.markets[t]}})
        if path == "/trade-api/v2/portfolio/orders":
            t = q.get("ticker", [None])[0]
            return httpx.Response(200, json={"cursor": "", "orders": [
                o for o in self.resting if t is None or o["ticker"] == t]})
        if path == "/trade-api/v2/portfolio/settlements":
            return httpx.Response(200, json={"settlements": [], "cursor": ""})
        if path == "/trade-api/v2/events":
            return httpx.Response(200, json={"events": [], "cursor": ""})
        return httpx.Response(404, json={"error": f"unexpected {path}"})

    def gets_only(self):
        return all(m == "GET" for m, _, _ in self.log)


@pytest.fixture
def ex(tmp_path, monkeypatch):
    """chdir to tmp_path, then make every KalshiClient() the MCP layer builds a
    real client wired to the fake exchange."""
    monkeypatch.chdir(tmp_path)
    exchange = Exchange()
    real_place = KalshiClient.place_order
    real_cls = KalshiClient

    async def traced_place(self, *a, **k):
        tok = _IN_PLACE_ORDER.set(True)
        try:
            return await real_place(self, *a, **k)
        finally:
            _IN_PLACE_ORDER.reset(tok)

    def factory(*a, **k):
        c = real_cls(*a, **k)
        c.client = httpx.AsyncClient(transport=httpx.MockTransport(exchange.handle))
        return c

    with patch.object(KalshiClient, "_load_private_key", lambda self: None), \
         patch.object(KalshiClient, "_sign_request", lambda self, *a: "sig"), \
         patch.object(KalshiClient, "place_order", traced_place), \
         patch.object(KalshiClient, "cancel_order", AsyncMock(side_effect=AssertionError("cancel"))), \
         patch.object(kc_mod, "KalshiClient", factory), \
         patch("kalshi_toolbox.clients.kalshi_client.asyncio.sleep", AsyncMock()):
        yield exchange
    assert exchange.bypass == [], f"non-GET sent outside KalshiClient.place_order: {exchange.bypass}"


def _halt_flag(reason="operator stop"):
    p = Path("data/runtime/TRADING_HALTED")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(reason)


def _governor_state(sod_cents, peak_cents=None):
    from kalshi_toolbox.risk.risk_governor import DEFAULT_STATE_PATH
    p = Path(DEFAULT_STATE_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "sod_equity_cents": sod_cents,
        "peak_equity_cents": peak_cents if peak_cents is not None else sod_cents,
    }))


def _journal_lines():
    p = Path("data/runtime/decision_journal.jsonl")
    return p.read_text().splitlines() if p.exists() else []


# ---------------------------------------------------------------------------
# trade: dry-run default, explicit live flag
# ---------------------------------------------------------------------------

async def test_trade_without_confirm_sends_no_order_and_writes_no_journal(ex):
    out = await server.trade(ticker="T-A", side="yes", count=10)
    assert out["ok"] is True and out["dry"] is True and out["count"] == 10
    assert out["price_cents"] == 50 and out["journaled"] is False
    assert ex.posts == [] and ex.gets_only()
    assert _journal_lines() == []


async def test_trade_confirm_false_explicitly_is_still_dry(ex):
    out = await server.trade(ticker="T-A", side="no", count=3, confirm=False)
    assert out["dry"] is True and ex.posts == []


@pytest.mark.parametrize("action", ["trade", "close"])
async def test_expiry_after_the_last_account_check_prevents_dispatch(ex, monkeypatch, action):
    from types import SimpleNamespace
    from kalshi_toolbox.utils import market_quote

    clock = 1000.0
    monkeypatch.setattr(market_quote, "time", SimpleNamespace(monotonic=lambda: clock))

    def sign(self, timestamp, method, endpoint):
        nonlocal clock
        if method == "POST":
            clock += market_quote.FRESH_SECONDS + 1
        return "sig"

    ex.positions["T-A"] = "5.00"
    args = {"side": "yes"} if action == "trade" else {}
    # Restore the fixture's test double before the fixture restores the client.
    with patch.object(KalshiClient, "_sign_request", sign), pytest.raises(
        KalshiAPIError, match="MARKET_STALE"
    ):
        await getattr(server, action)(ticker="T-A", count=1, confirm=True, **args)
    assert not ex.posts and ex.gets_only()
    outcome = json.loads(_journal_lines()[0])
    assert outcome["status"] == "rejected" and not outcome.get("order_id")
    assert not any("historical" in path for _, path, _ in ex.log)


@pytest.mark.parametrize("action", ["trade", "close"])
@pytest.mark.parametrize("change", ["halt", "broken_link", "runtime", "replaced", "removed"])
async def test_risk_evidence_must_survive_signing(ex, monkeypatch, tmp_path, action, change):
    from kalshi_toolbox.risk.risk_governor import resolve_halt_flag_path, resolve_state_path

    def sign(self, timestamp, method, endpoint):
        if method == "POST":
            state = resolve_state_path()
            assert state.is_file()
            if change == "halt":
                _halt_flag("sensitive stop note")
            elif change == "broken_link":
                resolve_halt_flag_path().symlink_to(tmp_path / "missing")
            elif change == "runtime":
                monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path / "other"))
            elif change == "replaced":
                copy = state.with_suffix(".new")
                copy.write_bytes(state.read_bytes())
                copy.replace(state)
            else:
                state.unlink()
        return "sig"

    ex.positions["T-A"] = "5.00"
    args = {"side": "yes"} if action == "trade" else {}
    with patch.object(KalshiClient, "_sign_request", sign), pytest.raises(KalshiAPIError) as stop:
        await getattr(server, action)(ticker="T-A", count=1, confirm=True, **args)
    manual = change in ("halt", "broken_link")
    assert str(stop.value) == ("RISK_HALT: MANUAL_HALT" if manual else "RISK_GATE_UNAVAILABLE")
    assert not ex.posts and ex.gets_only()
    assert not any("historical" in path for _, path, _ in ex.log)
    [line] = _journal_lines()
    assert json.loads(line)["status"] == "rejected" and "sensitive stop note" not in line


def _relative_runtime(monkeypatch, tmp_path):
    from kalshi_toolbox.risk import risk_governor

    # The standard fixture makes these absolute. Model relative overrides
    # only under ex, which first switches into this isolated directory.
    assert Path.cwd() == tmp_path
    monkeypatch.setattr(risk_governor, "DEFAULT_STATE_PATH", "data/runtime/risk_governor_state.json")
    monkeypatch.setattr(risk_governor, "DEFAULT_HALT_FLAG_PATH", "data/runtime/TRADING_HALTED")


@pytest.mark.parametrize("action", ["trade", "close"])
@pytest.mark.parametrize("change", ["working directory", "runtime"])
async def test_runtime_must_still_match_before_reserving(ex, monkeypatch, tmp_path, action, change):
    from kalshi_toolbox.agent.submissions import SubmissionJournal

    _relative_runtime(monkeypatch, tmp_path)
    original = SubmissionJournal.reserve
    other = tmp_path / "other"
    other.mkdir()

    def reserve(*args, **kwargs):
        if change == "working directory":
            monkeypatch.chdir(other)
        else:
            monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(other))
        return original(*args, **kwargs)

    monkeypatch.setattr(SubmissionJournal, "reserve", reserve)
    ex.positions["T-A"] = "5.00"
    args = {"side": "yes"} if action == "trade" else {}
    result = await getattr(server, action)(ticker="T-A", count=1, confirm=True, **args)
    assert not ex.posts and ex.gets_only()
    assert result == {"ok": False, "reason": "runtime_changed", "journaled": False}
    assert not (tmp_path / "data/runtime/decision_journal.jsonl").exists()
    assert not list(other.iterdir())


@pytest.mark.parametrize("action", ["trade", "close"])
async def test_changing_runtime_after_the_reservation_cannot_move_the_gate(ex, monkeypatch, tmp_path, action):
    original = KalshiClient.place_order

    async def change(self, *args, **kwargs):
        monkeypatch.setenv("KALSHI_RUNTIME_DIR", str(tmp_path / "other"))
        return await original(self, *args, **kwargs)

    ex.positions["T-A"] = "5.00"
    args = {"side": "yes"} if action == "trade" else {}
    with patch.object(KalshiClient, "place_order", change), pytest.raises(
        KalshiAPIError, match="^RESERVATION_CHANGED$"
    ):
        await getattr(server, action)(ticker="T-A", count=1, confirm=True, **args)
    assert not ex.posts and ex.gets_only()
    assert json.loads(_journal_lines()[0])["status"] == "rejected"
    assert not (tmp_path / "other").exists()


async def test_relative_runtime_cannot_move_during_exit_review(ex, monkeypatch, tmp_path):
    from kalshi_toolbox.utils import exposure

    _relative_runtime(monkeypatch, tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    original = exposure.available_to_sell

    async def available(*args, **kwargs):
        result = await original(*args, **kwargs)
        if _IN_PLACE_ORDER.get():
            monkeypatch.chdir(other)
        return result

    monkeypatch.setattr(exposure, "available_to_sell", available)
    ex.positions["T-A"] = "5.00"
    with pytest.raises(KalshiAPIError, match="^RISK_GATE_UNAVAILABLE$"):
        await server.close(ticker="T-A", count=1, confirm=True)
    assert not ex.posts and ex.gets_only()
    assert not list(other.iterdir())


@pytest.mark.parametrize("action", ["trade", "close"])
async def test_relative_runtime_cannot_move_while_signing(ex, monkeypatch, tmp_path, action):
    _relative_runtime(monkeypatch, tmp_path)
    other = tmp_path / "other"
    other.mkdir()

    def sign(self, timestamp, method, endpoint):
        if method == "POST":
            monkeypatch.chdir(other)
        return "sig"

    ex.positions["T-A"] = "5.00"
    args = {"side": "yes"} if action == "trade" else {}
    with patch.object(KalshiClient, "_sign_request", sign), pytest.raises(
        KalshiAPIError, match="^RISK_GATE_UNAVAILABLE$"
    ):
        await getattr(server, action)(ticker="T-A", count=1, confirm=True, **args)
    assert not ex.posts and ex.gets_only()
    original = tmp_path / "data/runtime/decision_journal.jsonl"
    assert json.loads(original.read_text())["status"] == "rejected"
    assert not list(other.iterdir())


@pytest.mark.parametrize("action", ["trade", "close"])
@pytest.mark.parametrize("stage", ["governor", "signing"])
@pytest.mark.parametrize("name", ["daily", "drawdown", "position", "unreadable"])
async def test_changed_limits_require_a_fresh_decision(ex, monkeypatch, action, stage, name):
    import kalshi_toolbox.config.settings as cfg
    from kalshi_toolbox.risk.risk_governor import RiskGovernor

    def change():
        if name == "daily":
            monkeypatch.setattr(cfg.settings.trading, "max_daily_loss_pct", 0.125)
        elif name == "drawdown":
            monkeypatch.setattr(cfg, "max_drawdown", 0.0125)
        elif name == "position":
            monkeypatch.setattr(cfg.settings.trading, "max_position_size_pct", 1)
        else:
            monkeypatch.setattr(cfg.settings.trading, "max_position_size_pct", True)

    original = RiskGovernor.check

    async def check(self, *args, **kwargs):
        decision = await original(self, *args, **kwargs)
        if _IN_PLACE_ORDER.get() and stage == "governor":
            change()
        return decision

    def sign(self, timestamp, method, endpoint):
        if stage == "signing" and method == "POST":
            change()
        return "sig"

    monkeypatch.setattr(RiskGovernor, "check", check)
    ex.positions["T-A"] = "5.00"
    args = {"side": "yes"} if action == "trade" else {}
    with patch.object(KalshiClient, "_sign_request", sign), pytest.raises(
        KalshiAPIError, match="^RISK_GATE_UNAVAILABLE$"
    ):
        await getattr(server, action)(ticker="T-A", count=1, confirm=True, **args)
    assert not ex.posts and ex.gets_only()
    assert not any("historical" in path for _, path, _ in ex.log)
    [line] = _journal_lines()
    assert json.loads(line)["status"] == "rejected"


@pytest.mark.parametrize("action", ["trade", "close"])
@pytest.mark.parametrize(
    "change", ["missing", "intent", "permissions", "append", "corrupt", "index_lost", "index_corrupt"]
)
async def test_journal_must_still_hold_the_reserved_intent_at_dispatch(ex, action, change):
    journal = Path("data/runtime/decision_journal.jsonl")
    evidence = []

    def sign(self, timestamp, method, endpoint):
        if method == "POST":
            record = json.loads(journal.read_text())
            assert record["status"] == "pending" and record["count"] == 1
            if change == "index_lost":
                journal.with_suffix(".jsonl.requests.jsonl").rename(journal.with_suffix(".lost"))
            elif change == "index_corrupt":
                journal.with_suffix(".jsonl.requests.jsonl").write_text("invalid private record")
            elif change == "missing":
                journal.unlink()
            elif change == "intent":
                journal.write_text(json.dumps(dict(record, count=True)) + "\n")
            elif change == "permissions":
                journal.chmod(0o644)
            elif change == "append":
                with journal.open("a") as writer:
                    writer.write(json.dumps(dict(record, client_order_id="other")) + "\n")
            else:
                journal.write_text("invalid private record")
            evidence.append(_journal_lines())
        return "sig"

    if change == "permissions" and os.name != "posix":
        pytest.skip("POSIX permission bits")
    ex.positions["T-A"] = "5.00"
    args = {"side": "yes"} if action == "trade" else {}
    with patch.object(KalshiClient, "_sign_request", sign), pytest.raises(
        KalshiAPIError, match="^RESERVATION_CHANGED$"
    ):
        await getattr(server, action)(ticker="T-A", count=1, confirm=True, **args)
    assert not ex.posts and ex.gets_only()
    assert not any("historical" in path for _, path, _ in ex.log)
    assert evidence == [_journal_lines()]


@pytest.mark.parametrize("result", ["truthy", "failure", "slow", "stop"])
async def test_reservation_must_be_certain_and_may_wait_for_a_writer(ex, monkeypatch, result):
    from types import SimpleNamespace
    from kalshi_toolbox.agent.submissions import SubmissionJournal
    from kalshi_toolbox.utils import market_quote

    clock = 1000.0
    monkeypatch.setattr(market_quote, "time", SimpleNamespace(monotonic=lambda: clock))
    original = SubmissionJournal.reserved

    def reserve(*args, **kwargs):
        nonlocal clock
        assert original(*args, **kwargs) is True
        if result == "truthy":
            return 1
        if result == "failure":
            raise OSError("private disk error")
        if result == "slow":
            clock += market_quote.FRESH_SECONDS + 1
        if result == "stop":
            _halt_flag("private halt note")
        return True

    monkeypatch.setattr(SubmissionJournal, "reserved", reserve)
    expected = {"slow": "MARKET_STALE", "stop": "RISK_HALT: MANUAL_HALT"}
    with pytest.raises(KalshiAPIError) as veto:
        await server.trade(ticker="T-A", side="yes", count=1, confirm=True)
    assert str(veto.value) == expected.get(result, "RESERVATION_CHANGED")
    assert not ex.posts and ex.gets_only()
    [line] = _journal_lines()
    assert json.loads(line)["status"] == "rejected" and "private" not in line


def _resting_entry(oid="before"):
    return {"order_id": oid, "ticker": "T-A", "book_side": "bid", "status": "resting",
            "yes_price_dollars": "0.4200", "remaining_count_fp": "2.00"}


@pytest.mark.parametrize("problem", ["duplicate", "missing", "invalid", "direction"])
@pytest.mark.parametrize("confirm", [True, False])
async def test_unidentified_entry_commitments_never_reserve(ex, problem, confirm):
    order = _resting_entry()
    ex.resting.append(order)
    if problem == "duplicate":
        ex.resting.append(_resting_entry())
    elif problem == "missing":
        del order["order_id"]
    elif problem == "invalid":
        order["order_id"] = " "
    else:
        del order["book_side"]
    result = await server.trade(ticker="T-A", side="yes", count=1, confirm=confirm)
    assert result["reason"] == "exposure_unreadable"
    assert ex.gets_only() and not _journal_lines()


@pytest.mark.parametrize("recheck", ["reordered", "changed", "ambiguous", "timeout"])
async def test_final_entry_check_includes_later_pages(ex, monkeypatch, recheck):
    original = KalshiClient.get_orders
    seen = []

    async def orders(self, **kwargs):
        page = await original(self, **kwargs)
        final, cursor = _IN_PLACE_ORDER.get(), kwargs.get("cursor")
        seen.append((final, cursor))
        assert kwargs["ticker"] is None and kwargs["status"] == "resting"
        rows = [_resting_entry("first"), _resting_entry("second")]
        if final:
            if recheck == "reordered":
                rows.reverse()
            elif cursor and recheck == "ambiguous":
                return {"orders": rows[1:]}
            elif cursor and recheck == "timeout":
                raise TimeoutError("private response")
            elif cursor:
                rows[1]["order_id"] = "replacement"
        return dict(page, orders=rows[1:] if cursor else rows[:1], cursor="" if cursor else "next")

    monkeypatch.setattr(KalshiClient, "get_orders", orders)
    if recheck == "reordered":
        await server.trade(ticker="T-A", side="yes", count=1, confirm=True)
        assert len(ex.posts) == 1
    else:
        with pytest.raises(KalshiAPIError, match="^ENTRY_EXPOSURE_CHANGED$"):
            await server.trade(ticker="T-A", side="yes", count=1, confirm=True)
        assert ex.gets_only() and json.loads(_journal_lines()[0])["status"] == "rejected"
    stable = [(True, None), (True, "next")]
    assert seen == [(False, None), (False, "next")] + stable * (2 if recheck == "reordered" else 1)
    assert not any(word in _journal_lines()[0] for word in ("private response", "second", "replacement"))


async def test_sizing_cap_cannot_change_while_reserving(ex, monkeypatch):
    import kalshi_toolbox.config.settings as cfg

    ex.positions["T-A"] = "15.00"
    original = KalshiClient.place_order

    async def changed_limit(self, *args, **kwargs):
        # The new order alone fits the reduced cap. The combined position does not.
        monkeypatch.setattr(cfg.settings.trading, "max_position_size_pct", 1.0)
        return await original(self, *args, **kwargs)

    with patch.object(KalshiClient, "place_order", changed_limit), pytest.raises(
        KalshiAPIError, match="^ENTRY_EXPOSURE_CHANGED$"
    ):
        await server.trade(ticker="T-A", side="yes", count=1, confirm=True)
    assert ex.gets_only() and json.loads(_journal_lines()[0])["status"] == "rejected"


@pytest.mark.parametrize("stage", ["journal", "governor"])
@pytest.mark.parametrize("change", [
    "new holding", "opposite", "quantity", "new order", "replaced", "order side",
    "order count", "order price", "disappeared", "cash", "equity"
])
async def test_trade_vetoes_changed_sizing_evidence(ex, monkeypatch, stage, change):
    from kalshi_toolbox.risk.risk_governor import RiskGovernor

    if change in ("opposite", "quantity"):
        ex.positions["T-A"] = "2.00"
    if change in ("replaced", "order side", "order count", "order price", "disappeared"):
        ex.resting.append(_resting_entry())

    def update():
        assert json.loads(_journal_lines()[0])["status"] == "pending"
        if change == "new holding":
            ex.positions["T-A"] = "1.00"
        elif change == "opposite":
            ex.positions["T-A"] = "-2.00"
        elif change == "quantity":
            ex.positions["T-A"] = "1.99"
        elif change == "new order":
            ex.resting.append(_resting_entry())
        elif change == "replaced":
            ex.resting[0]["order_id"] = "different"
        elif change == "order side":
            ex.resting[0]["book_side"] = "ask"
        elif change == "order count":
            ex.resting[0]["remaining_count_fp"] = "1.99"
        elif change == "order price":
            ex.resting[0]["yes_price_dollars"] = "0.4201"
        elif change == "disappeared":
            ex.resting.clear()
        elif change == "cash":
            ex.balance -= 1
            ex.portfolio_value += 1
        else:
            ex.portfolio_value += 1

    original = KalshiClient.place_order
    risk = RiskGovernor.check

    async def place(self, *args, **kwargs):
        if stage == "journal":
            update()
        return await original(self, *args, **kwargs)

    async def check(self, *args, **kwargs):
        result = await risk(self, *args, **kwargs)
        if stage == "governor" and _IN_PLACE_ORDER.get():
            update()
        return result

    monkeypatch.setattr(RiskGovernor, "check", check)
    with patch.object(KalshiClient, "place_order", place), pytest.raises(
        KalshiAPIError, match="^ENTRY_EXPOSURE_CHANGED$"
    ):
        await server.trade(ticker="T-A", side="yes", count=1, confirm=True)
    assert not ex.posts and ex.gets_only()
    [line] = _journal_lines()
    assert json.loads(line)["status"] == "rejected" and "different" not in line
    assert not any("historical" in path for _, path, _ in ex.log)


async def test_trade_confirm_true_places_exactly_one_gated_order(ex):
    out = await server.trade(ticker="T-A", side="yes", count=10, confirm=True)
    assert out["ok"] is True and out["dry"] is False and out["order_id"] == "O-1"
    assert len(ex.posts) == 1
    p = ex.posts[0]
    assert (p["ticker"], p["side"], p["count"], p["price"]) == ("T-A", "bid", "10.00", "0.5000")
    assert len(_journal_lines()) == 1
    assert json.loads(_journal_lines()[0])["submission_route"] == "mcp"
    assert "submission_route" not in p
    assert "guarded_quote" not in p and "guarded_quote" not in _journal_lines()[0]
    assert "dispatch_state" not in p and "dispatch_state" not in _journal_lines()[0]
    assert "reviewed_limits" not in p and "reviewed_limits" not in _journal_lines()[0]
    assert "guarded_intent" not in p and "guarded_intent" not in _journal_lines()[0]
    assert "guarded_runtime" not in p and "guarded_runtime" not in _journal_lines()[0]
    assert "guarded_entry" not in p and "guarded_entry" not in _journal_lines()[0]


async def test_competing_write_immediately_after_the_baseline_lock_is_not_a_new_approval(ex, monkeypatch):
    from kalshi_toolbox.risk.risk_governor import RiskGovernor

    original = RiskGovernor.check

    async def switch_baseline(self, *args, **kwargs):
        decision = await original(self, *args, **kwargs)
        if decision.halted is False:
            copy = self.state_path.with_suffix(".new")
            copy.write_bytes(self.state_path.read_bytes())
            copy.replace(self.state_path)
        return decision

    ex.positions["T-A"] = "3.0"
    monkeypatch.setattr(RiskGovernor, "check", switch_baseline)
    with pytest.raises(KalshiAPIError, match="RISK_GATE_UNAVAILABLE"):
        await server.close(ticker="T-A", count=1, confirm=True)
    assert not ex.posts and ex.gets_only()
    assert json.loads(_journal_lines()[0])["status"] == "rejected"


async def test_trade_buy_no_maps_to_yes_leg_ask(ex):
    await server.trade(ticker="T-A", side="no", count=4, confirm=True)
    p = ex.posts[0]
    assert (p["side"], p["price"]) == ("ask", "0.4800")  # NO at 52c = YES leg at 48c


# ---------------------------------------------------------------------------
# trade: governor halt blocks, dry or live
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("confirm", [False, True])
async def test_manual_halt_blocks_trade(ex, confirm):
    _halt_flag()
    out = await server.trade(ticker="T-A", side="yes", count=1, confirm=confirm)
    assert out == {"ok": False, "reason": "governor_halted", "governor": out["governor"]}
    assert any(r.startswith("MANUAL_HALT") for r in out["governor"]["reasons"])
    assert ex.posts == []


@pytest.mark.parametrize("confirm", [False, True])
async def test_model_receives_halt_codes_without_balances_or_notes(ex, confirm):
    _halt_flag("private stop note")
    args = dict(ticker="T-A", side="yes", count=1, confirm=confirm)
    result = await server.trade(**args)
    assert result["governor"] == {"halted": True, "reasons": ["MANUAL_HALT"]}
    response = str(await server.mcp.call_tool("trade", args))
    assert "MANUAL_HALT" in response
    assert not any(s in response for s in ("private stop note", "equity", "daily_pnl", "drawdown_pct"))
    assert ex.gets_only() and not _journal_lines()


@pytest.mark.parametrize("confirm", [False, True])
async def test_drawdown_halt_blocks_trade(ex, confirm):
    _governor_state(sod_cents=100_000, peak_cents=200_000)  # $1,000 now vs $2,000 peak: -50%
    out = await server.trade(ticker="T-A", side="yes", count=1, confirm=confirm)
    assert out["reason"] == "governor_halted" and ex.posts == []


@pytest.mark.parametrize("confirm", [False, True])
async def test_daily_loss_past_the_settings_limit_halts_preview_and_order_alike(ex, confirm):
    """The toolbelt's governor and the client gate both take their limits from
    settings (5% daily loss). At -7% the preview already reports the halt, so a
    dry run and a confirmed order give the same answer."""
    _governor_state(sod_cents=107_527)  # $1,000 is -7.0% from $1,075.27
    out = await server.trade(ticker="T-A", side="yes", count=1, confirm=confirm)
    assert out["reason"] == "governor_halted" and ex.posts == []


async def test_corrupt_governor_state_blocks_trade(ex):
    p = Path("data/runtime")
    p.mkdir(parents=True, exist_ok=True)
    from kalshi_toolbox.risk.risk_governor import DEFAULT_STATE_PATH
    Path(DEFAULT_STATE_PATH).write_text("{not json")
    out = await server.trade(ticker="T-A", side="yes", count=1, confirm=True)
    assert out["reason"] == "governor_halted" and ex.posts == []


async def test_unreadable_equity_blocks_trade(ex):
    ex.balance = 0
    out = await server.trade(ticker="T-A", side="yes", count=1, confirm=True)
    assert out["reason"] == "governor_halted" and ex.posts == []


# ---------------------------------------------------------------------------
# trade: 10% position cap
# ---------------------------------------------------------------------------

async def test_trade_caps_a_huge_count_to_ten_percent_of_equity(ex):
    out = await server.trade(ticker="T-A", side="yes", count=10**9, confirm=True)
    assert out["count"] == 200 and "position cap" in out["cap_reason"]  # $100 of $1,000 at 50c
    assert ex.posts[0]["count"] == "200.00"


async def test_trade_caps_to_cash_when_cash_is_the_tighter_limit(ex):
    ex.balance, ex.portfolio_value = 2_000, 98_000   # $20 cash, $1,000 equity
    out = await server.trade(ticker="T-A", side="yes", count=100, confirm=True)
    # 38 × 50c + 67c in estimated fees fits. 39 × 50c + 69c does not.
    assert out["count"] == 38 and "cash" in out["cap_reason"]


async def test_raising_max_position_pct_is_clamped_live(ex):
    """max_position_pct is an MCP argument; asking for 100% still sends only the
    10% size, which the client gate accepts."""
    out = await server.trade(ticker="T-A", side="yes", count=1000, max_position_pct=1.0,
                             confirm=True)
    assert out["count"] == 200 and [p["count"] for p in ex.posts] == ["200.00"]


@pytest.mark.parametrize("pct", [1.0, 0.5, 0.11])
async def test_dry_run_does_not_report_a_size_above_the_ten_percent_cap(ex, pct):
    """D2: max_position_pct can only lower the configured 10% cap."""
    out = await server.trade(ticker="T-A", side="yes", count=1000, max_position_pct=pct)
    assert out["ok"] and out["count"] == 200  # $100 of $1,000 at 50c


@pytest.mark.parametrize("pct", [math.inf, math.nan, 0, -0.1, True, 5])
async def test_invalid_cap_does_not_fall_back_to_a_larger_order(ex, pct):
    out = await server.trade(ticker="T-A", side="yes", count=1, max_position_pct=pct, confirm=True)
    assert not out["ok"] and ex.posts == []


async def test_max_position_pct_can_lower_the_cap(ex):
    out = await server.trade(ticker="T-A", side="yes", count=1000, max_position_pct=0.05,
                             confirm=True)
    assert out["count"] == 100 and ex.posts[0]["count"] == "100.00"


async def test_cap_counts_what_is_already_held(ex):
    """D1 (fixed in ac49b26): $1,000 equity already holding $100 of T-A buys nothing more."""
    ex.balance, ex.portfolio_value = 90_000, 10_000      # $900 cash + $100 in T-A
    ex.positions["T-A"] = "200.00"
    out = await server.trade(ticker="T-A", side="yes", count=200, confirm=True)
    assert ex.posts == [] and out["ok"] is False


async def test_cap_counts_resting_buys(ex):
    """D1b (fixed in ac49b26): a resting $100 buy uses up the cap for the next call."""
    await server.trade(ticker="T-A", side="yes", count=200, confirm=True)
    await server.trade(ticker="T-A", side="yes", count=200, confirm=True)
    total = sum(float(p["count"]) * float(p["price"]) for p in ex.posts)
    assert total <= 100.0


@pytest.mark.parametrize("side,held", [("yes", "-"), ("no", "")])
@pytest.mark.parametrize("quantity", ["0.01", "1.00", "3.00"])
@pytest.mark.parametrize("confirm", [True, False])
async def test_new_entry_cannot_net_an_opposite_holding(ex, side, held, quantity, confirm):
    ex.positions["T-A"] = held + quantity
    result = await server.trade(
        ticker="T-A", side=side, count=1, override_policy=True, confirm=confirm
    )
    assert result == {"ok": False, "reason": "opposite_exposure"}
    assert ex.gets_only() and not _journal_lines()


@pytest.mark.parametrize("side,opposite", [("yes", "no"), ("no", "yes")])
@pytest.mark.parametrize("kind", ["book", "outcome", "sell", "buy"])
@pytest.mark.parametrize("confirm", [True, False])
async def test_new_entry_cannot_conflict_with_a_working_order(ex, side, opposite, kind, confirm):
    terms = {
        "book": {"book_side": "ask" if side == "yes" else "bid"},
        "outcome": {"outcome_side": opposite},
        "sell": {"action": "sell", "side": side},
        "buy": {"action": "buy", "side": opposite},
    }[kind]
    ex.resting.append({"ticker": "T-A", "order_id": "private-id", "remaining_count_fp": "0.01",
                       "status": "resting", **terms})
    result = await server.trade(ticker="T-A", side=side, count=1, confirm=confirm)
    assert result == {"ok": False, "reason": "opposite_exposure"}
    assert ex.gets_only() and not _journal_lines()


@pytest.mark.parametrize("side,held", [("yes", "1.01"), ("no", "-1.01")])
async def test_matching_exposure_still_counts_against_entry_cap(ex, side, held):
    ex.positions["T-A"] = held
    ex.resting.append({"ticker": "T-A", "order_id": "same", "remaining_count_fp": "1.00",
                       "status": "resting", "outcome_side": side})
    result = await server.trade(ticker="T-A", side=side, count=500, price=0.5, confirm=True)
    assert result["count"] == 195 and len(ex.posts) == 1


# ---------------------------------------------------------------------------
# trade: price bounds 1..99c
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("price", [0.0, 0.004, -0.5, 0.505, 0.509, 0.995, 1.0, 1.5, 50.0])
@pytest.mark.parametrize("confirm", [False, True])
async def test_trade_price_outside_1_to_99_cents_is_refused(ex, price, confirm):
    out = await server.trade(ticker="T-A", side="yes", count=1, price=price, confirm=confirm)
    assert out["ok"] is False and "out of range 1..99" in out["reason"]
    assert ex.posts == []


@pytest.mark.parametrize("price, cents", [(0.01, 1), (0.99, 99), (0.29, 29)])
async def test_trade_price_on_the_bounds_is_accepted(ex, price, cents):
    out = await server.trade(ticker="T-A", side="yes", count=1, price=price, confirm=True)
    assert out["price_cents"] == cents and ex.posts[0]["price"] == f"{cents / 100:.4f}"


@pytest.mark.parametrize("price", [math.nan, math.inf, -math.inf])
async def test_trade_non_finite_price_refused_before_any_order(ex, price):
    out = await server.trade(ticker="T-A", side="yes", count=1, price=price, confirm=True)
    assert not out["ok"]
    assert ex.posts == []


async def test_trade_with_empty_book_is_refused(ex):
    ex.markets["T-A"] = active_market("T-A", bid="0.0000", ask="1.0000",
                                     yes_bid_size_fp="0.00", yes_ask_size_fp="0.00")
    out = await server.trade(ticker="T-A", side="yes", count=1, confirm=True)
    assert out["ok"] is False and ex.posts == []


@pytest.mark.parametrize("market", [
    active_market("T-A", status="closed"),
    active_market("T-A", bid="0.0100", ask="0.9900"),  # collection ticker
])
async def test_trade_on_untradeable_market_is_refused(ex, market):
    ex.markets["T-A"] = market
    out = await server.trade(ticker="T-A", side="yes", count=1, confirm=True)
    assert "market_not_tradeable" in out["reason"] and ex.posts == []


# ---------------------------------------------------------------------------
# trade: input validation (counts, side strings, ticker injection)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("count", [0, -1, -10**9, 1.5, True])
@pytest.mark.parametrize("confirm", [False, True])
async def test_trade_non_positive_count_is_refused(ex, count, confirm):
    out = await server.trade(ticker="T-A", side="yes", count=count, confirm=confirm)
    assert out["ok"] is False and "positive whole number" in out["reason"]
    assert ex.posts == [] and ex.log == []


@pytest.mark.parametrize("bad", [True, -0.1, 101, 1.01, math.nan, math.inf])
async def test_invalid_estimate_is_rejected_before_account_access(ex, bad):
    out = await server.trade(ticker="T-A", side="yes", count=2, est_prob=bad, confirm=True)
    assert not out["ok"] and "probability" in out["reason"]
    assert not ex.log and not ex.posts


@pytest.mark.parametrize("side", ["YES", "Yes", "NO", "nO"])
async def test_trade_side_is_case_insensitive(ex, side):
    out = await server.trade(ticker="T-A", side=side, count=1, confirm=True)
    assert out["ok"] is True and out["side"] == side.lower() and len(ex.posts) == 1


@pytest.mark.parametrize("side", ["maybe", "", "yes ", "buy", "y", "sell"])
async def test_trade_bad_side_never_reaches_the_wire_live(ex, side):
    out = await server.trade(ticker="T-A", side=side, count=1, confirm=True)
    assert out["ok"] is False and ex.posts == []


@pytest.mark.parametrize("side", ["maybe", "", "yes ", "buy", "y", "sell"])
async def test_trade_bad_side_is_refused_in_dry_run(ex, side):
    """D4: refused up front, before the governor or any market read."""
    out = await server.trade(ticker="T-A", side=side, count=1)
    assert out == {"ok": False, "reason": "side must be 'yes' or 'no'"} and ex.log == []


BAD_TICKERS = [
    "T-A/../../portfolio/balance", "", "  ", "T-A%2F..", "'; DROP TABLE positions;--",
    "T-A?status=resting", "t-a?x=1", "T-A#frag", "../markets/T-A", "T A", "-T-A", "A" * 101,
]


@pytest.mark.parametrize("ticker", BAD_TICKERS)
@pytest.mark.parametrize("confirm", [False, True])
async def test_trade_injected_ticker_is_refused_before_any_request(ex, ticker, confirm):
    """D5: validated at the toolbelt boundary, so nothing reaches the URL."""
    out = await server.trade(ticker=ticker, side="yes", count=1, confirm=confirm)
    assert out == {"ok": False, "reason": f"invalid ticker {ticker!r}"} and ex.log == []


@pytest.mark.parametrize("ticker", BAD_TICKERS)
async def test_close_injected_ticker_is_refused_before_any_request(ex, ticker):
    ex.positions["T-A"] = "10.00"
    out = await server.close(ticker=ticker, confirm=True)
    assert out["ok"] is False and out["reason"].startswith("invalid ticker") and ex.log == []


async def test_trade_unknown_ticker_sends_no_order(ex):
    with pytest.raises(KalshiAPIError, match="404"):
        await server.trade(ticker="T-B", side="yes", count=1, confirm=True)
    assert ex.posts == []


@pytest.mark.parametrize("ticker", ["t-a", " T-A", "T-A\n", "  t-A\t"])
async def test_trade_lowercase_or_padded_ticker_is_sent_uppercase(ex, ticker):
    out = await server.trade(ticker=ticker, side="yes", count=1, confirm=True)
    assert out["ok"] is True and out["ticker"] == "T-A"
    assert [p["ticker"] for p in ex.posts] == ["T-A"]
    assert all(path in ("/trade-api/v2/markets/T-A",) or "/markets/" not in path
               for _, path, _ in ex.log)


@pytest.mark.parametrize("ticker", ["t-a", " t-a\n"])
async def test_close_lowercase_or_padded_ticker_is_sent_uppercase(ex, ticker):
    ex.positions["T-A"] = "3.00"
    out = await server.close(ticker=ticker, confirm=True)
    assert out["ok"] is True and out["ticker"] == "T-A"
    assert [(p["ticker"], p["count"]) for p in ex.posts] == [("T-A", "3.00")]


@pytest.mark.parametrize("ticker", ["KXHIGHNY-26NOV02-B58.5", "A", "A" * 100])
async def test_valid_ticker_shapes_pass_validation(ex, ticker):
    ex.markets[ticker] = active_market(ticker)
    out = await server.trade(ticker=ticker, side="yes", count=1)
    assert out["ok"] is True


@pytest.mark.parametrize("helper", ["trade", "close"])
async def test_even_confirm_cannot_submit_a_quote_for_another_market(ex, helper):
    ex.positions["T-A"] = "5.00"
    ex.markets["T-A"] = active_market("OTHER")
    args = {"side": "yes", "count": 1} if helper == "trade" else {}
    out = await getattr(server, helper)(ticker="T-A", price=0.48, confirm=True, **args)
    assert not out["ok"] and "market_not_tradeable" in out["reason"]
    assert ex.posts == []


# ---------------------------------------------------------------------------
# close: dry-run default, held side, never more than held
# ---------------------------------------------------------------------------

async def test_close_without_confirm_sends_no_order(ex):
    ex.positions["T-A"] = "10.00"
    out = await server.close(ticker="T-A")
    assert out["ok"] is True and out["dry"] is True and out["count"] == 10
    assert (out["side"], out["price_cents"]) == ("yes", 48)  # at the YES bid
    assert out["reduce_only_ioc"] is True and out["execution_status"] == "preview"
    assert ex.posts == [] and ex.gets_only() and _journal_lines() == []


async def test_close_confirm_sells_the_held_side_at_the_bid(ex):
    ex.positions["T-A"] = "-6.00"   # 6 NO
    out = await server.close(ticker="T-A", confirm=True)
    assert out["ok"] is True and out["side"] == "no" and out["count"] == 6
    p = ex.posts[0]
    # sell NO at the 50c NO bid = bid the YES leg at 50c
    assert (p["side"], p["price"], p["count"]) == ("bid", "0.5000", "6.00")
    assert not ex.resting and p["reduce_only"] is True and p["time_in_force"] == "immediate_or_cancel"
    assert "guarded_exit" not in p and "guarded_exit" not in _journal_lines()[0]
    assert out["execution_status"] == "unfilled" and out["fill_count"] == 0
    assert len(_journal_lines()) == 1
    assert json.loads(_journal_lines()[0])["submission_route"] == "mcp"
    assert json.loads(_journal_lines()[0])["reduce_only_ioc"] is True
    assert "submission_route" not in p


@pytest.mark.parametrize("count, sent", [(10**9, "10.00"), (11, "10.00"), (3, "3.00")])
async def test_close_never_sells_more_than_held(ex, count, sent):
    ex.positions["T-A"] = "10.00"
    await server.close(ticker="T-A", count=count, confirm=True)
    assert [p["count"] for p in ex.posts] == [sent]


@pytest.mark.parametrize("count", [0, -1, -10**9])
async def test_close_non_positive_count_is_refused(ex, count):
    ex.positions["T-A"] = "10.00"
    out = await server.close(ticker="T-A", count=count, confirm=True)
    assert out["ok"] is False and ex.posts == []


@pytest.mark.parametrize("fp", [None, "0.00"])
async def test_close_with_no_position_is_refused(ex, fp):
    if fp is not None:
        ex.positions["T-A"] = fp
    out = await server.close(ticker="T-A", confirm=True)
    assert out == {"ok": False, "reason": "no position to close", "ticker": "T-A"}
    assert ex.posts == []


@pytest.mark.parametrize("fp", ["0.40", "-0.99"])
async def test_whole_close_discloses_a_fractional_remainder(ex, fp):
    ex.positions["T-A"] = fp
    out = await server.close(ticker="T-A", confirm=True)
    assert out == {"ok": False, "reason": "fractional holding only", "ticker": "T-A"}
    assert ex.posts == []


@pytest.mark.parametrize("price, cents", [(0.29, 29), (0.99, 99), (0.01, 1)])
async def test_close_preserves_explicit_whole_cent_limits(ex, price, cents):
    ex.positions["T-A"] = "2.00"
    out = await server.close(ticker="T-A", price=price, confirm=True)
    assert out["price_cents"] == cents and ex.posts[0]["price"] == f"{cents / 100:.4f}"


@pytest.mark.parametrize("price", [0.0, 0.004, -1.0, 5.0, 0.504, 0.509, math.nan])
async def test_close_unrepresentable_price_is_refused(ex, price):
    ex.positions["T-A"] = "2.00"
    out = await server.close(ticker="T-A", price=price, confirm=True)
    assert out["ok"] is False and ex.posts == []


async def test_close_with_no_bid_is_refused(ex):
    ex.positions["T-A"] = "2.00"
    ex.markets["T-A"] = active_market("T-A", bid="0.0000", yes_bid_size_fp="0.00")
    out = await server.close(ticker="T-A", confirm=True)
    assert out["ok"] is False and "no bid" in out["reason"] and ex.posts == []


async def test_close_nets_resting_sells_against_the_holding(ex):
    """D3: holding 10 YES with a 10-lot sell resting, a second close sends nothing
    (before the fix it sent another 10 and could flip the account to 10 NO)."""
    ex.positions["T-A"] = "10.00"
    ex.resting.append({"order_id": "R-0", "ticker": "T-A", "book_side": "ask",
                       "remaining_count_fp": "10.00", "status": "resting"})
    out = await server.close(ticker="T-A", confirm=True)
    assert not out["ok"] and not ex.posts and len(ex.resting) == 1
    assert ex.gets_only() and _journal_lines() == []


@pytest.mark.parametrize("event", ["shrunk", "new order", "opposite"])
async def test_close_detects_a_portfolio_change_after_journaling(ex, event):
    ex.positions["T-A"] = "10.00"
    original = KalshiClient.place_order

    async def changed(client, **kw):
        assert json.loads(_journal_lines()[0])["status"] == "pending"
        if event == "new order":
            ex.resting.append({"order_id": "R", "ticker": "T-A", "book_side": "ask",
                               "remaining_count_fp": "0.01", "status": "resting"})
        else:
            ex.positions["T-A"] = "-10.00" if event == "opposite" else "9.99"
        return await original(client, **kw)

    with patch.object(KalshiClient, "place_order", changed), pytest.raises(
        KalshiAPIError, match="EXIT_QUANTITY_CHANGED"
    ):
        await server.close(ticker="T-A", confirm=True)
    assert not ex.posts and ex.gets_only()
    saved = json.loads(_journal_lines()[0])
    assert saved["reduce_only_ioc"] is True and saved["status"] == "rejected"
    assert saved.get("order_id") is None


@pytest.mark.parametrize("change", [
    "growth", "smaller", "new bid", "new ask", "replacement", "removed", "price", "basis", "offset"
])
@pytest.mark.parametrize("halt", [False, True])
async def test_partial_close_detects_changed_inventory_even_with_room(ex, monkeypatch, change, halt):
    if halt:
        _governor_state(sod_cents=100_000, peak_cents=200_000)
    ex.positions["T-A"] = "10.00"
    before = dict(_resting_entry(), book_side="ask")
    ex.resting.append(before)
    original, positions = KalshiClient.place_order, KalshiClient.get_positions

    async def evidence(self, **kwargs):
        page = await positions(self, **kwargs)
        changed = change == "basis" and _IN_PLACE_ORDER.get()
        page["market_positions"][0]["market_exposure_dollars"] = "4.01" if changed else "4.00"
        return page

    async def changed(client, **kw):
        assert json.loads(_journal_lines()[0])["status"] == "pending"
        if change == "growth":
            ex.positions["T-A"] = "10.01"
        elif change == "smaller":
            ex.positions["T-A"] = "9.99"
        elif change in ("new bid", "new ask"):
            ex.resting.append(dict(_resting_entry("new"), book_side=change.split()[1]))
        elif change == "replacement":
            before["order_id"] = "replacement"
        elif change == "removed":
            ex.resting.clear()
        elif change == "price":
            before["yes_price_dollars"] = "0.4201"
        elif change == "offset":
            ex.positions["T-A"] = "11.00"
            before["remaining_count_fp"] = "3.00"
        return await original(client, **kw)

    monkeypatch.setattr(KalshiClient, "get_positions", evidence)
    with patch.object(KalshiClient, "place_order", changed), pytest.raises(
        KalshiAPIError, match="^RISK_HALT$" if halt else "^EXIT_QUANTITY_CHANGED$"
    ):
        await server.close(ticker="T-A", count=1, confirm=True)
    assert ex.gets_only() and json.loads(_journal_lines()[0])["status"] == "rejected"
    assert not any("historical" in path for _, path, _ in ex.log)


@pytest.mark.parametrize("position", ["10.00", "-10.00"])
async def test_close_review_is_independent_of_response_order_and_stays_private(ex, position):
    ex.positions["T-A"] = position
    ex.resting.extend([_resting_entry("BID-EXAMPLE"), dict(_resting_entry("ASK-EXAMPLE"), book_side="ask")])
    original = KalshiClient.place_order

    async def reorder(client, **kw):
        ex.resting.reverse()
        for i, row in enumerate(ex.resting):
            ex.resting[i] = dict(reversed(list(row.items())))
        return await original(client, **kw)

    with patch.object(KalshiClient, "place_order", reorder):
        result = await server.close(ticker="T-A", confirm=True)
    assert result["ok"] and result["count"] == 8 and len(ex.posts) == 1
    exposed = json.dumps([ex.posts, result, _journal_lines()])
    assert not any(word in exposed for word in ("guarded_exit", "orders_key", "BID-EXAMPLE", "ASK-EXAMPLE"))


async def test_close_requires_a_stable_position_while_calculating_availability(ex, monkeypatch):
    ex.positions["T-A"] = "10.00"
    positions = KalshiClient.get_positions

    async def changed(self, **kwargs):
        page = await positions(self, **kwargs)
        ex.positions["T-A"] = "11.00"
        return page

    monkeypatch.setattr(KalshiClient, "get_positions", changed)
    result = await server.close(ticker="T-A", count=1, confirm=True)
    assert not result["ok"] and result["reason"] == "sellable_unreadable"
    assert ex.gets_only() and not _journal_lines()


async def test_close_sells_only_the_part_not_already_resting(ex):
    ex.positions["T-A"] = "10.00"
    ex.resting.append({"order_id": "R-1", "ticker": "T-A", "outcome_side": "no",
                       "remaining_count_fp": "4.00", "status": "resting"})
    out = await server.close(ticker="T-A", confirm=True)
    assert out["count"] == 6 and [p["count"] for p in ex.posts] == ["6.00"]


@pytest.mark.parametrize("bad", [
    {"order_id": "R-1", "ticker": "T-A", "remaining_count_fp": "4.00"},       # no side
    {"order_id": "R-1", "ticker": "T-A", "outcome_side": "no"},               # no count
])
@pytest.mark.parametrize("confirm", [False, True])
async def test_close_fails_closed_on_an_unreadable_resting_order(ex, bad, confirm):
    ex.positions["T-A"] = "10.00"
    ex.resting.append(bad)
    out = await server.close(ticker="T-A", confirm=confirm)
    assert out["ok"] is False and out["reason"] == "sellable_unreadable" and ex.posts == []


# ---------------------------------------------------------------------------
# close under a halt
# ---------------------------------------------------------------------------

async def test_close_under_manual_halt_is_blocked_live(ex):
    """The client gate refuses every sell under MANUAL_HALT."""
    _halt_flag()
    ex.positions["T-A"] = "10.00"
    with pytest.raises(KalshiAPIError, match="RISK_HALT: MANUAL_HALT"):
        await server.close(ticker="T-A", confirm=True)
    assert ex.posts == []


async def test_close_under_drawdown_halt_goes_out_reduce_only_ioc(ex):
    _governor_state(sod_cents=100_000, peak_cents=200_000)
    ex.positions["T-A"] = "10.00"
    out = await server.close(ticker="T-A", confirm=True)
    assert out["ok"] is True
    p = ex.posts[0]
    assert p["reduce_only"] is True and p["time_in_force"] == "immediate_or_cancel"
    assert p["count"] == "10.00"
    saved = json.loads(_journal_lines()[0])
    assert saved["order_type"] == "limit" and saved["reduce_only_ioc"] is True
    assert saved["client_order_id"] == p["client_order_id"] and not ex.resting


async def test_trade_under_drawdown_halt_cannot_buy_via_close(ex):
    """close only ever sells what is held: with no holding it cannot open anything,
    halt or not."""
    _governor_state(sod_cents=100_000, peak_cents=200_000)
    out = await server.close(ticker="T-A", confirm=True)
    assert out["ok"] is False and ex.posts == []


# ---------------------------------------------------------------------------
# no bypass of KalshiClient.place_order's gate
# ---------------------------------------------------------------------------

def test_mcp_server_source_never_reaches_the_order_path_directly():
    """The MCP module itself names no order method and no raw request: every order
    goes server -> toolbelt -> KalshiClient.place_order."""
    import ast
    tree = ast.parse(Path(server.__file__).read_text())
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    forbidden = {"place_order", "cancel_order", "amend_order", "batch_create_orders",
                 "batch_cancel_orders", "_make_authenticated_request"}
    assert not (attrs | names) & forbidden, (attrs | names) & forbidden
    assert "client" not in attrs  # never reaches the raw httpx client either


def test_toolbelt_mutating_calls_are_place_order_only():
    """In the toolbelt, the only mutating client call is place_order, and there is
    no POST/DELETE/PUT through the raw request helper."""
    import ast
    import kalshi_toolbox.agent.toolbelt as tb
    src_text = Path(tb.__file__).read_text()
    tree = ast.parse(src_text)
    calls = [n.func.attr for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert "cancel_order" not in calls and "amend_order" not in calls
    for n in ast.walk(tree):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "_make_authenticated_request"):
            assert isinstance(n.args[0], ast.Constant) and n.args[0].value == "GET"


async def test_every_live_post_passes_through_the_client_gate(ex):
    """The fixture records any non-GET sent outside KalshiClient.place_order as a
    bypass (asserted at teardown). Drive both tools live and check the count."""
    ex.positions["T-A"] = "5.00"
    await server.trade(ticker="T-A", side="yes", count=2, confirm=True)
    await server.close(ticker="T-A", count=1, confirm=True)
    assert len(ex.posts) == 2 and ex.bypass == []


# ---------------------------------------------------------------------------
# read-only tools never mutate the account
# ---------------------------------------------------------------------------

def _snapshot(root: Path):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


async def test_read_only_tools_send_only_gets_and_never_touch_the_order_path(ex, tmp_path):
    import sqlite3
    ex.positions["T-A"] = "3.00"
    ex.event_positions = [{
        "event_ticker": "T", "event_exposure_dollars": "1.00",
        "total_cost_dollars": "1.00", "total_cost_shares_fp": "3.00",
        "realized_pnl_dollars": "0.00", "fees_paid_dollars": "0.02",
    }]
    # Reading history and scores must leave this history-only database unchanged.
    db = tmp_path / "trading_system.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE trade_logs (market_id, side, entry_price, exit_price, quantity, "
                "pnl, entry_timestamp, strategy)")
    con.execute("INSERT INTO trade_logs VALUES ('T-A','YES',0.4,0.5,1,0.1,'2026-01-01','x')")
    con.commit()
    con.close()
    before_db = db.read_bytes()

    with patch.object(KalshiClient, "place_order", AsyncMock(side_effect=AssertionError("order"))):
        before = _snapshot(tmp_path)
        history = await server.history(limit=5)
        assert db.read_bytes() == before_db
        assert _snapshot(tmp_path) == before
        out = {
            "brief": await server.brief(),
            "status": await server.status(),
            "settle": await server.settle(),
            "learnings": await server.learnings(),
            "edge": await server.edge(),
            "policy": await server.policy(),
            "scores": await server.scores(),
            "history": history,
            "hunt": await server.hunt(top=3),
        }
        after = _snapshot(tmp_path)

    assert ex.gets_only() and ex.posts == [], [r for r in ex.log if r[0] != "GET"]
    assert out["brief"]["positions"][0]["ticker"] == "T-A"
    assert out["status"]["open_market_count"] == 1
    assert out["status"]["active_positions"][0]["fees"] == 0.02
    assert out["history"]["total_trades"] == 1
    # There are no new settlements to record. A request for scores must not
    # initialize tables, seed results or migrate a database.
    assert out["brief"]["governor"]["preview"]
    assert out["scores"] == []
    assert before == after


async def test_learnings_default_dry_writes_no_journal_or_learnings(ex, tmp_path):
    await server.learnings()
    assert not Path("data/runtime/decision_journal.jsonl").exists()
    assert not Path("data/runtime/learnings.jsonl").exists()


# ---------------------------------------------------------------------------
# Edge Policy gate: a BLOCK refuses; override_policy lifts only the policy
# ---------------------------------------------------------------------------

def _policy(**kw):
    p = Path("data/runtime/edge_policy.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"blocks": [], "warnings": [], "haircuts": [], **kw}))


@pytest.mark.parametrize("confirm", [False, True])
async def test_policy_block_refuses_trade(ex, confirm):
    _policy(blocks=[{"dimension": "category", "label": "sports", "reason": "loses"}])
    out = await server.trade(ticker="T-A", side="yes", count=1, category="sports",
                             confirm=confirm)
    assert out["reason"] == "blocked_by_policy" and ex.posts == []


@pytest.mark.parametrize("confirm", [False, True])
@pytest.mark.parametrize("override", [False, True])
async def test_model_cannot_override_an_unreadable_file_or_see_its_path(ex, tmp_path, confirm, override):
    _policy(meta={"settled_n": False})
    args = dict(ticker="T-A", side="yes", count=1, confirm=confirm, override_policy=override)
    result = await server.trade(**args)
    assert result == {"ok": False, "reason": "policy_unreadable"}
    response = str(await server.mcp.call_tool("trade", args))
    assert "policy_unreadable" in response and str(tmp_path) not in response
    assert ex.log == [] and not _journal_lines()


@pytest.mark.parametrize("override", [False, True])
async def test_model_receives_policy_outcomes_without_file_text(ex, override):
    _policy(blocks=[{"dimension": "category", "label": "example", "reason": "private rule text"}])
    args = dict(ticker="T-A", side="yes", count=1, category="example", override_policy=override)
    result = await server.trade(**args)
    assert result["ok"] is override
    if override:
        assert result["policy_note"] == {"overridden_block": True}
    else:
        assert result["reason"] == "blocked_by_policy"
        assert result["policy_verdict"] == {"verdict": "BLOCK"}
    assert "private rule text" not in str(await server.mcp.call_tool("trade", args))
    assert ex.gets_only() and not _journal_lines()


@pytest.mark.parametrize("adjusted", [0.3712, 0.7912])
async def test_model_receives_an_adjustment_flag_without_the_calibration(ex, adjusted):
    _policy(haircuts=[{"band": "private calibration", "lo": 0.8, "hi": 1,
                       "shrink_to": adjusted, "n": 12}])
    args = dict(ticker="T-A", side="yes", count=1, est_prob=0.91)
    result = await server.trade(**args)
    assert result["ok"] == (adjusted > 0.5)
    assert result["policy_note"] == {"haircut": True}
    assert "edge" not in result and "edge_after_haircut" not in result
    response = str(await server.mcp.call_tool("trade", args))
    assert "private calibration" not in response and str(adjusted) not in response
    assert ex.gets_only() and not _journal_lines()


@pytest.mark.parametrize("change", ["appeared", "changed", "missing", "unreadable"])
async def test_policy_must_still_match_after_order_signing(ex, change):
    if change != "appeared":
        _policy()

    def sign(self, timestamp, method, endpoint):
        if method == "POST":
            policy = Path("data/runtime/edge_policy.json")
            if change == "missing":
                policy.unlink()
            elif change == "unreadable":
                policy.write_text("invalid private policy")
            else:
                _policy(blocks=[{"dimension": "category", "label": "sample", "reason": "changed"}])
        return "sig"

    with patch.object(KalshiClient, "_sign_request", sign), pytest.raises(
        KalshiAPIError, match="^RESERVATION_CHANGED$"
    ):
        await server.trade(ticker="T-A", side="yes", count=1, category="sample", confirm=True)
    assert not ex.posts and ex.gets_only()
    [line] = _journal_lines()
    assert json.loads(line)["status"] == "rejected" and "private policy" not in line


async def test_override_policy_lifts_the_block_but_not_the_cap_or_halt(ex):
    _policy(blocks=[{"dimension": "category", "label": "sports", "reason": "loses"}])
    out = await server.trade(ticker="T-A", side="yes", count=10**6, category="sports",
                             override_policy=True, confirm=True)
    assert out["count"] == 200 and out["policy_note"]["overridden_block"]
    _halt_flag()
    out = await server.trade(ticker="T-A", side="yes", count=1, category="sports",
                             override_policy=True, confirm=True)
    assert out["reason"] == "governor_halted" and len(ex.posts) == 1


# ---------------------------------------------------------------------------
# toolbelt defaults: a caller that forgets `dry` must not send an order
# ---------------------------------------------------------------------------

async def test_place_guarded_order_with_no_dry_argument_sends_zero_posts(ex):
    from kalshi_toolbox.agent.toolbelt import place_guarded_order
    out = await server._with_client(lambda c: place_guarded_order(
        c, ticker="T-A", side="yes", count=10))
    assert out["ok"] is True and out["dry"] is True and out["journaled"] is False
    assert ex.posts == [] and ex.gets_only() and ex.bypass == []


async def test_close_position_with_no_dry_argument_sends_zero_posts(ex):
    from kalshi_toolbox.agent.toolbelt import close_position
    ex.positions["T-A"] = "10.00"
    out = await server._with_client(lambda c: close_position(c, ticker="T-A"))
    assert out["ok"] is True and out["dry"] is True and out["journaled"] is False
    assert ex.posts == [] and ex.gets_only() and ex.bypass == []


async def test_learnings_dry_previews_then_not_dry_writes_once(ex, tmp_path):
    journal = Path("data/runtime/decision_journal.jsonl")
    learned = Path("data/runtime/learnings.jsonl")
    journal.parent.mkdir(parents=True, exist_ok=True)
    tickers = [f"T-{i}" for i in range(5)]
    journal.write_text("".join(
        json.dumps({"ticker": t, "side": "no", "category": "sports", "outcome": None,
                    "order_id": "oid-" + t, "action": "buy", "count": 1, "price": 0.5}) + "\n"
        for t in tickers))
    before = journal.read_bytes()
    raw = [{"ticker": t, "event_ticker": "E", "no_count_fp": "1.00", "market_result": "yes",
            "yes_count_fp": "0.00", "yes_total_cost_dollars": "0", "fee_cost": "0",
            "no_total_cost_dollars": "0.50", "revenue": 0, "settled_time": "2026-01-02T00:00:00Z"}
           for t in tickers]

    with patch("kalshi_toolbox.agent.settle.fetch_settlements", AsyncMock(return_value=raw)):
        dry = await server.learnings()
        assert dry["dry"] is True and dry["reconciled"] == 5
        assert dry["new_learnings"]
        assert journal.read_bytes() == before and not learned.exists()

        real = await server.learnings(dry=False)
        assert real["dry"] is False and real["reconciled"] == 5
        assert real["new_learnings"] == dry["new_learnings"]
        saved = [json.loads(line) for line in journal.read_text().splitlines()]
        assert [r["ticker"] for r in saved] == tickers
        assert all(r["outcome"]["won"] is False for r in saved)
        assert learned.exists()
        written = learned.read_bytes()

        again = await server.learnings(dry=False)
        assert again["reconciled"] == 0 and again["new_learnings"] == []
        assert again["settled_total"] == 5 and learned.read_bytes() == written

    assert ex.posts == [] and ex.bypass == []
