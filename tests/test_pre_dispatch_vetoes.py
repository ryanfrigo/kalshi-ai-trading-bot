"""A local veto still applies if a state check stalls before transport."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from kalshi_toolbox.clients.kalshi_client import KalshiClient, KalshiOrderBlocked
from kalshi_toolbox.config import trading_mode
from kalshi_toolbox.risk.risk_governor import DispatchState
from kalshi_toolbox.utils import market_quote
from tests import test_mcp_mutating as fake
from tests import test_trading_scope as helpers
from tests.test_dispatch_window import submit
from tests.test_order_post_retry import BODY, POST_PATH

ex = fake.ex
client = helpers.client


@pytest.mark.parametrize("action", ["trade", "close"])
@pytest.mark.parametrize("stage", ["sign", "stat"])
@pytest.mark.parametrize("cause", ["expired", "backwards", "mode", "revoked"])
async def test_last_local_checks_precede_transport(ex, monkeypatch, action, stage, cause):
    mode = SimpleNamespace(live_trading_enabled=True, paper_trading_mode=False)
    monkeypatch.setattr(trading_mode, "settings", SimpleNamespace(trading=mode))
    ex.positions["T-A"] = "5.00"
    clock = 10_000.0
    monkeypatch.setattr(market_quote, "time", SimpleNamespace(monotonic=lambda: clock))
    original = DispatchState.stopped
    applied = []
    signed = False

    def veto():
        nonlocal clock
        applied.append(stage)
        if cause == "expired":
            clock += market_quote.FRESH_SECONDS + 1
        elif cause == "backwards":
            clock -= 1
        elif cause == "mode":
            mode.paper_trading_mode = True
        else:
            trading_mode.stop_current_run()

    def sign(self, timestamp, method, endpoint):
        nonlocal signed
        if method == "POST":
            signed = True
            if stage == "sign":
                veto()
        return "fictional"

    def inspect_flag(state):
        stopped = original(state)
        if signed and stage == "stat":
            veto()
        return stopped

    reason = "MARKET_STALE" if cause in {"expired", "backwards"} else "ORDER_BLOCKED"
    with (
        trading_mode.trading_scope(True),
        patch.object(KalshiClient, "_sign_request", sign),
        patch.object(DispatchState, "stopped", inspect_flag),
        pytest.raises(KalshiOrderBlocked, match=reason),
    ):
        await submit(action)
    assert signed and applied == [stage]
    assert ex.gets_only() and not ex.posts
    assert not any("historical" in path for _, path, _ in ex.log)
    [line] = fake._journal_lines()
    result = json.loads(line)
    assert result["status"] == "rejected" and not result.get("order_id")


@pytest.mark.parametrize("operation", ["locations", "capture"])
async def test_missing_state_never_reaches_preparation(client, operation):
    with (
        patch.object(DispatchState, operation, side_effect=OSError("private marker")),
        pytest.raises(KalshiOrderBlocked, match="^RISK_GATE_UNAVAILABLE$"),
    ):
        await client._make_authenticated_request("POST", POST_PATH, json_data=BODY)
    client._sign_request.assert_not_called()
    client.client.request.assert_not_awaited()


@pytest.mark.parametrize("reduce_only", [None, 0, 1, "true", "false", {}])
def test_transport_flag_requires_an_actual_boolean(reduce_only):
    from kalshi_toolbox.clients.kalshi_client import build_order_v2_payload

    with pytest.raises(ValueError, match="reduce_only"):
        build_order_v2_payload(
            "DEMO", "example", "yes", "sell", 1, "limit", yes_price=50, reduce_only=reduce_only
        )


@pytest.mark.parametrize("reduce_only", [True, False])
async def test_an_unrecognized_exit_review_cannot_reach_the_governor(client, reduce_only):
    with (
        patch.object(client, "get_balance") as balance,
        pytest.raises(KalshiOrderBlocked, match="^EXIT_QUANTITY_CHANGED$"),
    ):
        await client.place_order(
            "DEMO",
            "example",
            "yes",
            "sell",
            1,
            "limit",
            yes_price=50,
            reduce_only=reduce_only,
            guarded_exit=object(),
        )
    balance.assert_not_called()
    client._sign_request.assert_not_called()
    client.client.request.assert_not_awaited()
