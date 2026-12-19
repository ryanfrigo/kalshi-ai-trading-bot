"""Local errors cannot expose private data or trigger an extra write."""
import traceback
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiAPIError, KalshiOrderBlocked, KalshiClient
from tests.test_order_post_retry import _client
from tests.test_risk_gate_fail_closed import _client_with_mocked_request, _healthy_decision, _place
from tests.test_reduce_only_exit import (
    _gov,
    _halt,
    _client as _exit_client,
    _place as _sell,
    LIMIT_HALT,
    TICKER,
)

PRIVATE = "synthetic-private-value"


def safe(error):
    rendered = "".join(traceback.format_exception_only(type(error), error))
    assert PRIVATE not in rendered
    assert PRIVATE not in "".join(
        traceback.format_exception(type(error), error, error.__traceback__)
    )


@pytest.mark.parametrize("kind", ["key", "sign"])
def test_key_and_signing_errors_never_interpolate_local_errors(kind):
    c = object.__new__(KalshiClient)
    c.private_key_path = "fictional"
    c.private_key = None
    c.logger = Mock()
    target = "read_private_key_pem" if kind == "key" else "sign_text"
    with patch("kalshi_toolbox.clients.kalshi_client." + target, side_effect=ValueError(PRIVATE)):
        with pytest.raises(KalshiAPIError) as exc:
            if kind == "key":
                c._load_private_key()
            else:
                c._sign_request("0", "GET", "/fictional")
    assert PRIVATE not in repr(c.logger.mock_calls)
    safe(exc.value)


@pytest.mark.parametrize(
    "change",
    [
        {"halted": None},
        {"halted": 0},
        {"halted": ""},
        {"reasons": ["MANUAL_HALT: " + PRIVATE]},
        {"reasons": None},
        {"current_equity_cents": True},
        {"current_equity_cents": 99999.9},
        {"current_equity_cents": "100000"},
        {"current_equity_cents": -1},
        {"current_equity_cents": 0},
    ],
)
@pytest.mark.parametrize("action", ["buy", "sell"])
def test_malformed_governor_result_cannot_authorize_either_action(change, action):
    c = _client_with_mocked_request()
    fields = vars(_healthy_decision())
    fields.update(change)
    with _gov(SimpleNamespace(**fields)), pytest.raises(KalshiOrderBlocked) as exc:
        _place(c, action)
    c._make_authenticated_request.assert_not_awaited()
    safe(exc.value)


@pytest.mark.parametrize(
    "reason", ["MANUAL_HALT", "DRAWDOWN", "DAILY_LOSS", "STATE_CORRUPT", "UNKNOWN"]
)
def test_halt_keeps_only_an_allowlisted_reason(reason):
    c = _client_with_mocked_request()
    with _gov(_halt(f"{reason}: {PRIVATE}")), pytest.raises(KalshiOrderBlocked) as exc:
        _place(c, "buy")
    safe(exc.value)
    assert str(exc.value).startswith("RISK_HALT")
    if reason != "UNKNOWN":
        assert reason in str(exc.value)
    else:
        assert reason not in str(exc.value)


def test_limit_refusal_does_not_render_equity_or_position_value():
    c = _client_with_mocked_request()
    with _gov(_healthy_decision(123456)), pytest.raises(KalshiOrderBlocked) as exc:
        _place(c, "buy", count=10000)
    assert str(exc.value) == "POSITION_CAP"


def test_internal_governor_error_is_redacted_even_with_an_unconfigured_logger():
    c = _client_with_mocked_request()
    c.logger = Mock()
    with patch(
        "kalshi_toolbox.risk.risk_governor.RiskGovernor.check",
        new=AsyncMock(side_effect=RuntimeError(PRIVATE)),
    ):
        with pytest.raises(KalshiOrderBlocked) as exc:
            _place(c, "buy")
    assert PRIVATE not in repr(c.logger.mock_calls)
    assert str(exc.value) == "RISK_GATE_UNAVAILABLE"
    safe(exc.value)


@pytest.mark.parametrize(
    "conflict",
    [
        {"subaccount": 1},
        {"subaccount_number": 1},
        {"market_ticker": "OTHER"},
        {"exchange_index": True},
        {"position": 1},
        {"position": "10.01"},
    ],
)
def test_limit_only_exit_refuses_conflicting_held_evidence(conflict):
    client = _exit_client([dict(ticker=TICKER, position_fp="10.00", **conflict)])
    with _gov(LIMIT_HALT), pytest.raises(KalshiOrderBlocked):
        _sell(client)
    assert not client.posts


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["DELETE", "PATCH", "PUT", "POST"])
@pytest.mark.parametrize("fault", [408, 429, 503, "timeout", "response"])
async def test_non_read_methods_never_repeat_after_unknown_results(method, fault):
    calls = []

    def handle(request):
        calls.append(request.method)
        if fault == "timeout":
            raise httpx.ReadTimeout(PRIVATE)
        if fault == "response":
            return httpx.Response(200, content=b"{")
        return httpx.Response(fault, json={"details": PRIVATE})

    c = _client(handle)
    try:
        with patch.object(c, "_sign_request", return_value="mock"), patch(
            "kalshi_toolbox.clients.kalshi_client.asyncio.sleep", AsyncMock()
        ), pytest.raises(KalshiAPIError) as exc:
            await c._make_authenticated_request(method, "/other/" + PRIVATE)
        assert calls == [method]
        safe(exc.value)
    finally:
        await c.close()
