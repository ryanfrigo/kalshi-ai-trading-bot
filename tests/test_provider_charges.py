"""Uncertain model requests, identical retries and reported credits. No network."""

import asyncio
from decimal import Inexact, ROUND_DOWN, localcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest

from kalshi_toolbox.clients.openrouter_client import OpenRouterClient
from kalshi_toolbox.config.settings import settings


def reply(cost=0.4, text="ok"):
    usage = SimpleNamespace(cost=cost, prompt_tokens=1000, completion_tokens=500)
    msg = SimpleNamespace(content=text)
    return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=msg)])


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings.trading, "daily_ai_cost_limit", 10.0)

    def client(*events):
        c = OpenRouterClient(api_key="test")
        c.logger = MagicMock()
        c.client.chat.completions.create = AsyncMock(side_effect=list(events))
        return c

    return client


@pytest.mark.parametrize("value", [0, 0.123456789, 10.01])
async def test_observed_response_cost_takes_precedence_over_token_table(make, value):
    client = make(reply(value))
    assert await client.get_completion("fiction") == "ok"
    assert client.total_cost == value
    assert make().daily_tracker.total_cost == value
    summary = client.get_cost_summary()
    assert summary["reported_charges"] == 1 and summary["estimated_charges"] == 0
    assert await client._check_daily_limits() is (value < 10)


async def test_response_without_amount_identified_as_estimate(make):
    sample = reply()
    del sample.usage.cost
    client = make(sample)
    assert await client.get_completion("fiction") == "ok"
    assert client.total_cost == pytest.approx(0.0105)
    summary = client.get_cost_summary()
    assert summary["reported_charges"] == 0 and summary["estimated_charges"] == 1


def rejection(status, *, body=None, wait=None):
    request = httpx.Request("POST", "https://openrouter.invalid/fixture")
    if body is None:
        body = {"error": {"code": status}}
    headers = {"Retry-After": str(wait)} if wait is not None else {}
    response = httpx.Response(status, request=request, headers=headers, json=body or {})
    return openai.APIStatusError("sensitive fixture", response=response, body=body or {})


def marker(client):
    return Path(client.usage_file + ".pending")


@pytest.mark.parametrize(
    "failure",
    [
        TimeoutError("sensitive fixture"),
        RuntimeError("503 sensitive fixture"),
        OSError("sensitive fixture"),
        rejection(408),
        rejection(502),
        rejection(500),
        rejection(429, body={"error": {"code": 429}, "usage": {"cost": 0.003}}),
        rejection(429, body={"error": {"code": 429, "metadata": {"cost": 0.1}}}),
        rejection(429, body={}),
        rejection(503, body={"error": {"code": 502}}),
        rejection(503, body={"error": {"code": "503"}}),
        reply(-1),
        reply(float("nan")),
        reply("1.02"),
        reply(True),
        reply(None),
    ],
)
async def test_uncertain_billing_keeps_hold_without_retry_or_sensitive_failure_text(
    make, failure, monkeypatch
):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    client = make(failure, reply())
    assert await client.get_completion("private material") is None
    assert client.client.chat.completions.create.await_count == 1
    assert marker(client).stat().st_mode & 0o077 == 0
    assert b"private" not in marker(client).read_bytes()
    fresh = make(reply())
    assert not await fresh._check_daily_limits()
    assert await fresh.get_trading_decision({}, {}) is None
    fresh.client.chat.completions.create.assert_not_awaited()
    assert "sensitive fixture" not in str(client.logger.mock_calls)


async def test_prior_request_holds_before_dispatch_and_reconciles_once(make):
    client = make()
    other = make(reply())

    async def during_request(**_):
        assert marker(client).is_file()
        assert await other.get_completion("second") is None
        assert not await make()._check_daily_limits()
        other.client.chat.completions.create.assert_not_awaited()
        return reply(0.42)

    client.client.chat.completions.create.side_effect = during_request
    assert await client.get_completion("first") == "ok"
    assert not marker(client).exists()
    assert make().daily_tracker.total_cost == 0.42


@pytest.mark.parametrize("kind", ["completion", "decision", "malformed"])
async def test_diagnostic_rows_have_no_private_text_or_proposal(make, kind):
    text = '{"action":"SKIP","confidence":0.42,"reasoning":"invented-private"}'
    client = make(reply(0.1, text if kind != "malformed" else "invented-private"))
    client._build_fallback_chain = lambda _: [client.default_model]
    client.db_manager = SimpleNamespace(upsert_daily_cost=AsyncMock(), log_llm_query=AsyncMock())
    if kind == "completion":
        await client.get_completion(
            "invented-private",
            strategy="invented-private",
            query_type="invented-private",
            market_id="invented-private",
        )
    else:
        await client.get_trading_decision(
            {"title": "invented-private"}, {"marker": "invented-private"}
        )
    client.db_manager.log_llm_query.assert_awaited_once()
    record = client.db_manager.log_llm_query.await_args.args[0]
    assert record.cost_usd == 0.1 and record.tokens_used == 1500
    assert record.query_type == "reported_charge"
    assert record.confidence_extracted is record.decision_extracted is record.market_id is None
    assert record.prompt == record.response == "[withheld]"
    assert "invented-private" not in repr(record)
    assert "invented-private" not in str(client.logger.mock_calls)


async def test_diagnostic_failure_cannot_expose_exception_or_repeat_job(make):
    client = make(reply(0.01), reply(0.05))
    error = RuntimeError("invented-private")
    client.db_manager = SimpleNamespace(
        upsert_daily_cost=AsyncMock(side_effect=error), log_llm_query=AsyncMock(side_effect=error)
    )
    assert await client.get_completion("invented-private") == "ok"
    assert client.client.chat.completions.create.await_count == 1
    assert "invented-private" not in str(client.logger.mock_calls)
    assert make().daily_tracker.total_cost == 0.01


async def test_two_billed_failures_reach_wrapper_once_per_attempt(make, monkeypatch):
    from kalshi_toolbox.clients.xai_client import XAIClient

    gateway = make(reply(0.25, ""), reply(0.35, ""))
    monkeypatch.setattr(gateway, "_build_fallback_chain", lambda _: ["a", "b"])
    first = XAIClient()
    first._openrouter_client = gateway
    assert await first.get_completion("fictional") is None
    assert first.daily_tracker.total_cost == pytest.approx(0.6)
    assert first.daily_tracker.request_count == 2
    assert first.request_count == 2
    assert not marker(first).exists()


async def test_wrapper_no_double_count_when_tasks_overlap(make):
    from kalshi_toolbox.clients.xai_client import XAIClient

    gateway = make()
    values = iter([0.25, 0.35])

    async def go(**_):
        await asyncio.sleep(0)
        return reply(next(values))

    gateway.client.chat.completions.create.side_effect = go
    wrapper = XAIClient()
    wrapper._openrouter_client = gateway
    assert await asyncio.gather(wrapper.get_completion("a"), wrapper.get_completion("b")) == [
        "ok",
        "ok",
    ]
    assert wrapper.daily_tracker.total_cost == pytest.approx(0.6)
    assert wrapper.daily_tracker.request_count == gateway.daily_tracker.request_count == 2
    assert make().daily_tracker.total_cost == pytest.approx(0.6)


async def test_cancellation_retains_inflight_evidence_after_restart(make):
    client = make(asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await client.get_trading_decision({}, {})
    assert not await make()._check_daily_limits()


async def test_one_client_serializes_overlapping_requests(make):
    client = make()
    events = []

    async def call(**_):
        events.append("start")
        await asyncio.sleep(0)
        events.append("end")
        return reply(0.03)

    client.client.chat.completions.create.side_effect = call
    results = await asyncio.gather(client.get_completion("a"), client.get_completion("b"))
    assert results == ["ok", "ok"] and events == ["start", "end"] * 2
    assert make().daily_tracker.total_cost == 0.06


@pytest.mark.parametrize("replace", ["ledger", "ticket", "remove"])
async def test_changed_request_evidence_does_not_credit_or_release_another_attempt(make, replace):
    client = make()

    async def change(**_):
        if replace == "ledger":
            Path(client.usage_file).write_bytes(b"changed")
        if replace == "ticket":
            marker(client).write_bytes(b"other")
        if replace == "remove":
            marker(client).unlink()
        return reply(0.15)

    client.client.chat.completions.create.side_effect = change
    assert await client.get_completion("first") is None
    assert not await client._check_daily_limits()
    assert not await make()._check_daily_limits()
    if replace == "ledger":
        assert Path(client.usage_file).read_bytes() == b"changed"
    if replace == "ticket":
        assert marker(client).read_bytes() == b"other"


@pytest.mark.parametrize("status", [429, 503])
async def test_explicit_status_honors_retry_after(make, monkeypatch, status):
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    client = make(rejection(status, wait=7), reply(0.13))
    assert await client.get_completion("fiction") == "ok"
    sleep.assert_awaited_once_with(7)
    assert not marker(client).exists()
    assert client.daily_tracker.total_cost == 0.13


async def test_response_billed_before_rejecting_missing_content(make):
    client = make(reply(10, ""), reply(0.1))
    assert await client.get_completion("fiction") is None
    assert client.client.chat.completions.create.await_count == 1
    assert make().daily_tracker.total_cost == 10 and not marker(client).exists()


async def test_unwritable_reservation_fails_before_dispatch(make, monkeypatch):
    import kalshi_toolbox.clients.budget as budget

    def fail(*_):
        raise PermissionError("private")

    client = make(reply())
    monkeypatch.setattr(budget, "_begin", fail)
    assert await client.get_completion("fiction") is None
    client.client.chat.completions.create.assert_not_awaited()


@pytest.mark.parametrize("change", ["location", "ledger", "token", "limit"])
async def test_recheck_a_new_reservation_before_any_model_request(make, tmp_path, monkeypatch, change):
    from kalshi_toolbox.clients import budget

    other = tmp_path / "other"
    other.mkdir()
    client = make(reply())
    pending = marker(client).absolute()
    begin = budget._begin

    def changed(path):
        token = begin(path)
        if change == "location":
            monkeypatch.chdir(other)
        elif change == "ledger":
            path.write_bytes(b"unconfirmed")
        elif change == "token":
            pending.write_bytes(b"different")
        else:
            monkeypatch.setattr(settings.trading, "daily_ai_cost_limit", 0.0)
        return token

    monkeypatch.setattr(budget, "_begin", changed)
    assert await client.get_completion("fiction") is None
    client.client.chat.completions.create.assert_not_awaited()
    assert not list(other.iterdir())
    if change == "token":
        assert pending.read_bytes() == b"different"
    if change == "ledger":
        assert Path(client.usage_file).read_bytes() == b"unconfirmed"


@pytest.mark.parametrize("value", [90, "invalid", "", "-1"])
async def test_unavailable_backoff_never_retries_early(make, monkeypatch, value):
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    client = make(rejection(429, wait=value), reply(0.13))
    assert await client.get_completion("fiction") is None
    assert client.client.chat.completions.create.await_count == 1
    sleep.assert_not_awaited()
    assert not marker(client).exists()


async def test_client_lifecycle_and_fallback_omit_model_and_spend(make, monkeypatch):
    from kalshi_toolbox.clients.xai_client import XAIClient

    log = MagicMock()
    monkeypatch.setattr(OpenRouterClient, "logger", log)
    monkeypatch.setattr(XAIClient, "logger", log)
    client = make(rejection(400), reply(0.97321))
    client.logger = log
    await client.get_completion("private", model="private-model")
    await client.close()
    await XAIClient().close()
    assert log.info.called
    for word in ["model=", "models=", "models_tried", "private-model", "0.97321", "today_cost"]:
        assert word not in str(log.mock_calls)


async def test_optional_db_diagnostics_do_not_echo_exception_or_path(make, monkeypatch):
    from kalshi_toolbox.utils import database

    log = MagicMock()
    monkeypatch.setattr(database.DatabaseManager, "logger", log)
    manager = database.DatabaseManager("fictional-private-file")
    monkeypatch.setattr(
        database.aiosqlite, "connect", MagicMock(side_effect=OSError("fictional-private-error"))
    )
    client = make(reply(0.1))
    client.db_manager = manager
    await client.get_completion("fiction")
    await client.close()
    assert log.error.call_count == 2
    assert "fictional-private" not in str(log.mock_calls)


async def test_decimal_cost_reaches_limit_in_both_trackers(make, monkeypatch):
    from kalshi_toolbox.clients.xai_client import XAIClient

    monkeypatch.setattr(settings.trading, "daily_ai_cost_limit", 0.8)
    gateway = make(reply(0.1), reply(0.7))
    wrapper = XAIClient()
    wrapper._openrouter_client = gateway
    await wrapper.get_completion("a")
    await wrapper.get_completion("b")
    assert gateway.total_cost == wrapper.total_cost == 0.8
    assert gateway.daily_tracker.total_cost == wrapper.daily_tracker.total_cost == 0.8
    assert not await wrapper._check_daily_limits()
    assert not await gateway._check_daily_limits()


@pytest.mark.parametrize("trap", [False, True])
async def test_embedding_program_cannot_round_down_the_spend_cap(make, monkeypatch, trap):
    from kalshi_toolbox.clients.xai_client import XAIClient

    monkeypatch.setattr(settings.trading, "daily_ai_cost_limit", 0.249)
    gateway = make(reply(0.124), reply(0.125), reply(0.05))
    wrapper = XAIClient()
    wrapper._openrouter_client = gateway
    with localcontext() as context:
        context.prec = 2
        context.rounding = ROUND_DOWN
        context.traps[Inexact] = trap
        assert await wrapper.get_completion("a") == "ok"
        assert await wrapper.get_completion("b") == "ok"
        assert await wrapper.get_completion("c") is None
    assert gateway.client.chat.completions.create.await_count == 2
    assert gateway.total_cost == wrapper.total_cost == 0.249
    assert gateway.daily_tracker.total_cost == wrapper.daily_tracker.total_cost == 0.249
    assert not await make()._check_daily_limits()
    assert not await XAIClient()._check_daily_limits()


async def test_positive_provider_charge_cannot_disappear_below_float_resolution(make, monkeypatch):
    import math

    cap = math.nextafter(1.0, math.inf)
    monkeypatch.setattr(settings.trading, "daily_ai_cost_limit", cap)
    client = make(reply(1.0), reply(1e-18), reply(0.05))
    assert await client.get_completion("a") == "ok"
    assert await client.get_completion("b") == "ok"
    assert await client.get_completion("c") is None
    assert client.client.chat.completions.create.await_count == 2
    assert cap == client.total_cost == make().daily_tracker.total_cost
    assert not await make()._check_daily_limits()


@pytest.mark.parametrize("evidence", ["zero", "missing", "partial"])
async def test_success_status_with_error_or_partial_generation_cannot_authorize_a_trade(make, evidence):
    sample = reply(0 if evidence == "zero" else 0.17, '{"action":"BUY","side":"YES"}')
    if evidence == "partial":
        sample.choices[0].finish_reason = "error"
    else:
        sample.error = {"message": "fictional-private-failure"}
    if evidence == "missing":
        del sample.usage.cost
    client = make(sample, reply())
    assert await client.get_completion("fiction") is None
    client.client.chat.completions.create.assert_awaited_once()
    assert "fictional-private" not in str(client.logger.mock_calls)
    if evidence == "missing":
        assert marker(client).exists()
        assert not await make()._check_daily_limits()
    else:
        assert not marker(client).exists()
        assert make().daily_tracker.total_cost == sample.usage.cost
        assert make().daily_tracker.request_count == 1


@pytest.mark.parametrize("raw", [
    b'{"error":{"code":400, "code":429}}',
    b'{"error":{"code":429},"cost":NaN}',
    b'{"error":{"code":429}, "metadata":{"id":"fixture"}}',
])
async def test_conflicting_rejection_is_never_retried(make, raw):
    request = httpx.Request("POST", "https://openrouter.invalid/fixture")
    response = httpx.Response(429, request=request, content=raw)
    exc = openai.APIStatusError("rejected", response=response, body={"code": 429})
    client = make(exc, reply())
    assert await client.get_completion("fixture") is None
    client.client.chat.completions.create.assert_awaited_once()
    assert marker(client).is_file()
