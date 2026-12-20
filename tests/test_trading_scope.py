"""Legacy bot mode can only narrow order access inside its task tree."""
import asyncio
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
import pytest_asyncio

from kalshi_toolbox.bot import TradingBot
from kalshi_toolbox.config.settings import settings
from kalshi_toolbox.clients.kalshi_client import KalshiClient, KalshiOrderBlocked
from kalshi_toolbox.jobs.execute import process_candidate, place_sell_limit_order
from kalshi_toolbox.jobs.track import run_tracking
from kalshi_toolbox.strategies.market_making import LimitOrder
from tests.test_strategies_unified_immediate import _mm, FakeKalshi
from tests.market_fixtures import active_market
from tests.test_order_post_retry import POST_PATH, BODY
from tests.test_preview_isolation import entry, rows
from kalshi_toolbox.utils.database import DatabaseManager


@pytest_asyncio.fixture
async def manager(tmp_path):
    db = DatabaseManager(str(tmp_path / "mode.db"))
    await db.initialize()
    return db


@pytest.fixture(autouse=True)
def _isolated_paper_mode(monkeypatch):
    monkeypatch.setattr(settings.trading, "live_trading_enabled", False)
    monkeypatch.setattr(settings.trading, "paper_trading_mode", True)


def configure(live):
    settings.trading.live_trading_enabled = live
    settings.trading.paper_trading_mode = not live


@pytest.fixture
def client():
    # No normal HTTP transport, credential load, or broker signing.
    c = object.__new__(KalshiClient)
    c.base_url = "https://example.invalid"
    c.api_key = "fictional"
    c._sign_request = Mock(return_value="sign")
    c.max_retries = 1
    c.backoff_factor = 0
    c.client = AsyncMock()
    c.client.request.return_value = httpx.Response(
        200, json={"status": "ok"}, request=httpx.Request("GET", "https://example.invalid")
    )
    yield c


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["DELETE", "POST", "PUT", "PATCH", "post"])
async def test_bot_run_pins_paper_across_tasks_after_a_second_bot_changes_settings(client, method):
    bot = TradingBot(False)

    async def write():
        with pytest.raises(KalshiOrderBlocked):
            await client._make_authenticated_request(method, POST_PATH, json_data=BODY)

    async def children():
        TradingBot(True)
        await asyncio.create_task(write())
        await write()

    with patch.object(bot, "_run_tasks", children):
        await bot.run()
    client._sign_request.assert_not_called()
    client.client.request.assert_not_awaited()


@pytest.mark.asyncio
async def test_paper_scope_still_allows_reads_but_cannot_be_widened(client):
    from kalshi_toolbox.config.trading_mode import trading_scope

    with trading_scope(False):
        with patch("kalshi_toolbox.clients.kalshi_client.asyncio.sleep", AsyncMock()):
            assert (await client.get_balance())["status"] == "ok"
        with pytest.raises(KalshiOrderBlocked):
            await client.place_order("T", "test", "yes", "buy", 1, "market", yes_price=40)
        with pytest.raises(KalshiOrderBlocked):
            await client.cancel_order("fictional")
        configure(True)
        with pytest.raises(ValueError):
            with trading_scope(True):
                pytest.fail("nested scope promoted a paper run")
    assert client.client.request.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "DELETE"])
async def test_revoke_during_rate_limit_before_send_stays_blocked(client, method):
    from kalshi_toolbox.config.trading_mode import trading_scope, entry_mode

    configure(True)

    async def revoke(*args):
        configure(False)

    with trading_scope(True):
        with patch("kalshi_toolbox.clients.kalshi_client.asyncio.sleep", revoke):
            with pytest.raises(KalshiOrderBlocked):
                await client._make_authenticated_request(method, POST_PATH, json_data=BODY)
        configure(True)
        assert entry_mode() is None
        with pytest.raises(KalshiOrderBlocked):
            await client.cancel_order("fictional")
    client.client.request.assert_not_awaited()


@pytest.mark.asyncio
async def test_child_outliving_run_cannot_use_an_expired_mode(client):
    from kalshi_toolbox.config.trading_mode import trading_scope

    configure(True)
    release = asyncio.Event()

    async def late():
        await release.wait()
        with pytest.raises(KalshiOrderBlocked):
            await client.cancel_order("fictional")

    with trading_scope(True):
        task = asyncio.create_task(late())
    release.set()
    await task
    client.client.request.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancelled_run_releases_its_scope():
    from kalshi_toolbox.config.trading_mode import trading_scope, entry_mode

    with pytest.raises(asyncio.CancelledError):
        with trading_scope(False):
            with trading_scope(False):
                assert entry_mode() is False
                raise asyncio.CancelledError()
    configure(True)
    assert entry_mode() is True


@pytest.mark.asyncio
async def test_stop_during_a_durable_buy_claim_marks_it_refused_before_dispatch(
    manager,
):
    configure(True)
    client = FakeKalshi({"market": active_market("MKT-1", bid="0.39", ask="0.41")})
    real_begin = manager.begin_entry

    async def change(*args):
        result = await real_begin(*args)
        configure(False)
        return result

    manager.begin_entry = change
    assert not await process_candidate(entry(), True, manager, client)
    assert not client.orders
    assert rows(manager, "SELECT state FROM entry_receipts") == [("rejected",)]
    assert not await manager.get_open_live_positions()


@pytest.mark.asyncio
async def test_stop_before_a_live_claim_keeps_a_nonlive_row_and_never_dispatches(
    manager,
):
    configure(True)
    client = FakeKalshi({"market": active_market("MKT-1", bid="0.39", ask="0.41")})
    original = client.get_balance

    async def change():
        configure(False)
        return await original()

    client.get_balance = change
    assert not await process_candidate(entry(), True, manager, client)
    assert not client.orders and not await manager.get_open_live_positions()


@pytest.mark.asyncio
async def test_paper_scope_blocks_explicit_tracking_and_selling():
    from kalshi_toolbox.config.trading_mode import trading_scope

    db, fake = AsyncMock(), AsyncMock()
    with trading_scope(False):
        with patch("kalshi_toolbox.jobs.track.KalshiClient") as constructor:
            await run_tracking(db, live=True)
        constructor.assert_not_called()
        assert not await place_sell_limit_order(entry(id=1, live=True), 0.50, db, fake, live=True)
    assert not db.mock_calls and not fake.mock_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "live,paper", [(True, True), (False, False), (1, False), (True, 0), (True, None)]
)
async def test_market_maker_rejects_inconsistent_settings(live, paper, monkeypatch):
    mm = _mm()
    # Keep the deliberately invalid pair local even if the autouse fixture changes.
    monkeypatch.setattr(settings.trading, "live_trading_enabled", live)
    monkeypatch.setattr(settings.trading, "paper_trading_mode", paper)
    proposal = LimitOrder("MM-1", "YES", 40.0, 7)
    await mm._place_limit_order(proposal)
    assert not mm.kalshi_client.orders
    assert proposal.status == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False])
async def test_direct_unified_cycle_observes_mode_before_initialization(live):
    from kalshi_toolbox.strategies import unified_trading_system as system

    configure(live)
    with patch.object(system, "UnifiedAdvancedTradingSystem") as setup:
        strategy = setup.return_value
        strategy.async_initialize = AsyncMock(side_effect=lambda: configure(not live))
        strategy.execute_unified_trading_strategy = AsyncMock()
        assert (
            await system.run_unified_trading_system(Mock(), Mock(), Mock())
            == system.TradingSystemResults()
        )
        strategy.async_initialize.assert_awaited_once()
        strategy.execute_unified_trading_strategy.assert_not_awaited()


@pytest.mark.parametrize("value", [0, "False", "1", 1, None])
def test_invalid_context_never_implicitly_selects_a_mode(value):
    from kalshi_toolbox.config.trading_mode import trading_scope

    with pytest.raises(ValueError):
        with trading_scope(value):
            pytest.fail("implicit trading mode accepted")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["timeout", "conflict", "invalid", "server", "recovered"])
async def test_unclear_submission_blocks_siblings_before_history_lookup(client, mode):
    from kalshi_toolbox.clients.kalshi_client import KalshiOrderOutcomeUnknown
    from kalshi_toolbox.config.trading_mode import trading_scope, entry_mode
    from tests.test_order_post_retry import receipt

    configure(True)
    release = asyncio.Event()
    blocked_at_lookup = []

    async def transport(**kwargs):
        if kwargs["method"] == "POST":
            if mode in ("timeout", "recovered"):
                raise httpx.ReadTimeout("simulation")
            code = {"server": 503, "conflict": 409, "invalid": 200}[mode]
            return httpx.Response(
                code, json={}, request=httpx.Request("POST", "https://example.invalid")
            )
        return httpx.Response(
            200, json={"balance": 123}, request=httpx.Request("GET", "https://example.invalid")
        )

    async def history(*args):
        blocked_at_lookup.append(entry_mode() is None)
        release.set()
        return receipt() if mode == "recovered" else None

    async def sibling():
        await release.wait()
        with pytest.raises(KalshiOrderBlocked):
            await client.cancel_order("another-order")
        assert (await client.get_balance())["balance"] == 123

    client.client.request.side_effect = transport
    with trading_scope(True), patch(
        "kalshi_toolbox.clients.kalshi_client.asyncio.sleep", AsyncMock()
    ), patch("kalshi_toolbox.clients.kalshi_client.find_order_by_request", history):
        watcher = asyncio.create_task(sibling())
        try:
            create = client._make_authenticated_request("POST", POST_PATH, json_data=BODY)
            if mode == "recovered":
                assert (await create)["recovered_by_client_order_id"]
            else:
                with pytest.raises(KalshiOrderOutcomeUnknown):
                    await create
            assert blocked_at_lookup == [True]
            assert entry_mode() is None
            await asyncio.wait_for(watcher, 2)
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
    assert entry_mode() is True
    assert [c.kwargs["method"] for c in client.client.request.await_args_list] == ["POST", "GET"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "DELETE"])
@pytest.mark.parametrize("outcome", ["cancelled", "timeout", "bad reply", "refused"])
async def test_only_a_definite_refusal_allows_another_scoped_write(client, method, outcome):
    from kalshi_toolbox.clients.kalshi_client import KalshiAPIError
    from kalshi_toolbox.config.trading_mode import trading_scope, entry_mode

    configure(True)
    if outcome == "cancelled":
        client.client.request.side_effect = asyncio.CancelledError
    elif outcome == "timeout":
        client.client.request.side_effect = httpx.ReadTimeout("simulation")
    else:
        client.client.request.return_value = httpx.Response(
            400 if outcome == "refused" else 200,
            content=b"[",
            request=httpx.Request(method, "https://example.invalid"),
        )
    with trading_scope(True), patch(
        "kalshi_toolbox.clients.kalshi_client.asyncio.sleep", AsyncMock()
    ), patch(
        "kalshi_toolbox.clients.kalshi_client.find_order_by_request", AsyncMock(return_value=None)
    ):
        with pytest.raises(asyncio.CancelledError if outcome == "cancelled" else KalshiAPIError):
            await client._make_authenticated_request(method, POST_PATH, json_data=BODY)
        assert entry_mode() is (True if outcome == "refused" else None)
    assert client.client.request.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["buy", "sell"])
@pytest.mark.parametrize("failure", [
    "unknown", "cancelled", "invalid", "unwritable", "conflict", "pending",
    "logging failed", "rejected but not saved", "rejected", "acknowledged",
])
async def test_journal_uncertainty_stops_the_whole_scoped_run(
    client, tmp_path, monkeypatch, action, failure
):
    from kalshi_toolbox.agent.submissions import SubmissionJournal
    from kalshi_toolbox.clients.kalshi_client import KalshiAPIError
    from kalshi_toolbox.config.trading_mode import entry_mode, run_blocks_write, trading_scope
    from tests.test_agent_toolbelt import _FillClient, _raising_journal, _submit

    class Exchange(_FillClient):
        async def place_order(self, **kwargs):
            if failure == "cancelled":
                raise asyncio.CancelledError
            if failure == "unknown":
                raise TimeoutError("fictional timeout")
            if failure.startswith("rejected"):
                raise KalshiAPIError("refused", status_code=400)
            return await super().place_order(**kwargs)

    if failure == "pending":
        (tmp_path / "j.jsonl").write_text('{"status":"pending"}\n')
        (tmp_path / "j.jsonl").chmod(0o600)
    elif failure == "conflict":
        from kalshi_toolbox.agent.submissions import SubmissionHold

        monkeypatch.setattr(SubmissionJournal, "finish", Mock(side_effect=SubmissionHold("journal_conflict")))
    elif failure in {"unwritable", "rejected but not saved", "logging failed"}:
        _raising_journal(monkeypatch)
        if failure == "logging failed":
            monkeypatch.setattr("kalshi_toolbox.agent.toolbelt.logger", Mock(
                warning=Mock(side_effect=OSError("private log error"))
            ))
    fake = Exchange({} if failure == "invalid" else {"order_id": "fictional", "fill_count_fp": "1.00"})
    complete = asyncio.Event()

    async def sibling():
        await complete.wait()
        if run_blocks_write():
            with pytest.raises(KalshiOrderBlocked):
                await client.place_order("T", "second", "yes", "buy", 1, "limit", yes_price=40)
            second = _FillClient({"order_id": "second"})
            destination = tmp_path / "unrelated"
            result = await _submit(action, second, destination)
            assert not result["ok"] and result["reason"] == "run_stopped"
            assert not second.placed and not destination.exists()
        return entry_mode()

    configure(True)
    with trading_scope(True):
        task = asyncio.create_task(sibling())
        try:
            if failure == "cancelled":
                with pytest.raises(asyncio.CancelledError):
                    await _submit(action, fake, tmp_path)
            else:
                result = await _submit(action, fake, tmp_path)
                assert result["ok"] is (failure in {"acknowledged", "unwritable", "logging failed"})
                if failure in {"unwritable", "logging failed"}:
                    assert result["order_id"] == "fictional" and not result["journaled"]
                    assert "do not resend" in result["warning"]
                if failure == "conflict" and action == "sell":
                    assert result["execution_status"] == "unverified"
        finally:
            complete.set()
            other_mode = await task
        assert other_mode is entry_mode()
        assert other_mode is (True if failure in {"rejected", "acknowledged"} else None)
        client.client.request.assert_not_awaited()
        with patch("kalshi_toolbox.clients.kalshi_client.asyncio.sleep", AsyncMock()):
            assert (await client.get_balance())["status"] == "ok"
    assert entry_mode() is True


@pytest.mark.asyncio
async def test_already_queued_order_never_leaves_after_another_orders_timeout(client):
    from kalshi_toolbox.clients.kalshi_client import KalshiOrderOutcomeUnknown
    from kalshi_toolbox.config.trading_mode import trading_scope

    configure(True)
    waiting = asyncio.Event()
    release = asyncio.Event()

    async def pause_first(*args):
        if not waiting.is_set():
            waiting.set()
            await release.wait()

    client.client.request.side_effect = httpx.ReadTimeout("simulation")
    with trading_scope(True), patch(
        "kalshi_toolbox.clients.kalshi_client.asyncio.sleep", pause_first
    ), patch(
        "kalshi_toolbox.clients.kalshi_client.find_order_by_request", AsyncMock(return_value=None)
    ):
        queued = asyncio.create_task(
            client._make_authenticated_request(
                "POST",
                POST_PATH,
                json_data={**BODY, "ticker": "SECOND", "client_order_id": "queued"},
            )
        )
        try:
            await asyncio.wait_for(waiting.wait(), 2)
            with pytest.raises(KalshiOrderOutcomeUnknown):
                await client._make_authenticated_request("POST", POST_PATH, json_data=BODY)
        finally:
            release.set()
            (result,) = await asyncio.gather(queued, return_exceptions=True)
        assert isinstance(result, KalshiOrderBlocked)
    client.client.request.assert_awaited_once()
    client._sign_request.assert_called_once()


@pytest.mark.asyncio
async def test_an_unrelated_read_error_does_not_invent_an_ambiguous_write(client):
    from kalshi_toolbox.clients.kalshi_client import KalshiAPIError
    from kalshi_toolbox.config.trading_mode import trading_scope, entry_mode

    configure(True)
    client.client.request.side_effect = httpx.ReadTimeout("simulation")
    with trading_scope(True), patch(
        "kalshi_toolbox.clients.kalshi_client.asyncio.sleep", AsyncMock()
    ):
        with pytest.raises(KalshiAPIError):
            await client.get_balance()
        assert entry_mode() is True
    client.client.request.assert_awaited_once()
