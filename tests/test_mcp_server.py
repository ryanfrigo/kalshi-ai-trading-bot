"""Tests for the Kalshi MCP server — the FastMCP distribution layer.

These tests are OFFLINE: KalshiClient is mocked, no network, no real orders. They
verify (1) the module imports and registers the expected tools with the right
read-only / destructive annotations, and (2) — the safety-critical property — that
the mutating tools (``trade``/``close``) do NOT touch the live order path when
``confirm=False`` (dry-run), and only place a live order when ``confirm=True``. The
mutating tools must always route through the guarded ``place_guarded_order`` /
``close_position`` functions (which enforce the governor + 10% cap); we assert the
MCP layer adds no bypass.
"""
from __future__ import annotations

import asyncio
import subprocess
import sys
from unittest.mock import AsyncMock, patch

import pytest

import kalshi_toolbox.mcp_server as server


# ---------------------------------------------------------------------------
# Registration / annotations
# ---------------------------------------------------------------------------

EXPECTED_TOOLS = {
    "brief", "settle", "learnings", "edge", "policy", "status",
    "scores", "history", "hunt", "trade", "close",
}
READ_ONLY = {"brief", "settle", "learnings", "edge", "policy", "status", "scores", "history", "hunt"}
MUTATING = {"trade", "close"}


def _list_tools():
    return asyncio.run(server.mcp.list_tools())


def test_module_imports_and_exposes_mcp_and_main():
    assert hasattr(server, "mcp")
    assert callable(server.main)


def test_expected_tools_registered():
    names = {t.name for t in _list_tools()}
    assert names == EXPECTED_TOOLS


def test_read_only_tools_annotated_read_only():
    by_name = {t.name: t for t in _list_tools()}
    for name in READ_ONLY:
        assert by_name[name].annotations.readOnlyHint is True, name


def test_mutating_tools_annotated_destructive_not_read_only():
    by_name = {t.name: t for t in _list_tools()}
    for name in MUTATING:
        ann = by_name[name].annotations
        assert ann.destructiveHint is True, name
        # Mutating tools must NOT be advertised as read-only.
        assert ann.readOnlyHint is not True, name


# ---------------------------------------------------------------------------
# Safety: mutating tools are dry-run by default and governor-gated
# ---------------------------------------------------------------------------

@pytest.fixture
def patched_client():
    """Patch KalshiClient so no network/credentials are needed; close() is async."""
    fake = AsyncMock()
    fake.close = AsyncMock()
    with patch("kalshi_toolbox.clients.kalshi_client.KalshiClient", return_value=fake):
        yield fake


async def test_trade_default_is_dry_run(patched_client):
    """trade() with no confirm must call place_guarded_order with dry=True."""
    with patch("kalshi_toolbox.agent.toolbelt.place_guarded_order", new=AsyncMock(
        return_value={"ok": True, "dry": True})) as pgo:
        await server.trade(ticker="KXTEST", side="yes", count=5)

    pgo.assert_awaited_once()
    assert pgo.call_args.kwargs["dry"] is True


async def test_trade_confirm_true_places_live(patched_client):
    """Only confirm=True flips the guarded call to a live (dry=False) order."""
    with patch("kalshi_toolbox.agent.toolbelt.place_guarded_order", new=AsyncMock(
        return_value={"ok": True, "dry": False})) as pgo:
        await server.trade(ticker="KXTEST", side="yes", count=5, confirm=True)

    pgo.assert_awaited_once()
    assert pgo.call_args.kwargs["dry"] is False


async def test_trade_routes_through_guarded_function_only(patched_client):
    """The MCP trade tool must NOT call client.place_order directly — it must go
    through place_guarded_order (the governor + cap gate). Even in dry mode the
    raw order path stays untouched."""
    with patch("kalshi_toolbox.agent.toolbelt.place_guarded_order", new=AsyncMock(
        return_value={"ok": True, "dry": True})) as pgo:
        await server.trade(ticker="KXTEST", side="no", count=3)

    pgo.assert_awaited_once()
    # No direct order placement bypassing the guard.
    patched_client.place_order.assert_not_called()


async def test_close_default_is_dry_run(patched_client):
    with patch("kalshi_toolbox.agent.toolbelt.close_position", new=AsyncMock(
        return_value={"ok": True, "dry": True})) as cp:
        await server.close(ticker="KXTEST")

    cp.assert_awaited_once()
    assert cp.call_args.kwargs["dry"] is True


async def test_close_confirm_true_places_live(patched_client):
    with patch("kalshi_toolbox.agent.toolbelt.close_position", new=AsyncMock(
        return_value={"ok": True, "dry": False})) as cp:
        await server.close(ticker="KXTEST", confirm=True)

    cp.assert_awaited_once()
    assert cp.call_args.kwargs["dry"] is False


async def test_brief_is_read_only_passthrough(patched_client):
    """A read-only tool forwards the underlying function's JSON unchanged and
    closes the client."""
    with patch("kalshi_toolbox.agent.toolbelt.account_brief", new=AsyncMock(
        return_value={"equity": 123.45, "positions": []})) as ab:
        out = await server.brief()

    ab.assert_awaited_once()
    assert out == {"equity": 123.45, "positions": []}
    patched_client.close.assert_awaited_once()


# ---------------------------------------------------------------------------
# status reads every page of positions
# ---------------------------------------------------------------------------

def _event_row(event, exposure="1.00"):
    return {"event_ticker": event, "event_exposure_dollars": exposure}


async def test_status_follows_the_positions_cursor(patched_client):
    pages = {
        None: {"event_positions": [_event_row("P1")], "cursor": "next"},
        "next": {"event_positions": [_event_row("P2", "2.50"), _event_row("FLAT", "0")], "cursor": ""},
    }
    patched_client.get_balance.return_value = {"balance": 1_000, "portfolio_value": 350}
    patched_client.get_positions.side_effect = lambda cursor=None, **_: pages[cursor]

    out = await server.status()

    assert [p["event"] for p in out["active_positions"]] == ["P1", "P2"]
    assert out["active_positions"][1]["exposure"] == 2.5
    assert out["equity"] == 13.5


async def test_status_raises_on_a_failed_later_page(patched_client):
    def page(cursor=None, **_):
        if cursor:
            raise ConnectionError("down")
        return {"event_positions": [_event_row("P1")], "cursor": "next"}

    patched_client.get_balance.return_value = {"balance": 0, "portfolio_value": 0}
    patched_client.get_positions.side_effect = page

    with pytest.raises(ConnectionError):  # a partial list would read as the whole book
        await server.status()
    patched_client.close.assert_awaited_once()


async def test_status_missing_money_is_unknown_and_explicit_zero_is_preserved(patched_client):
    patched_client.get_balance.return_value = {
        "balance": 0, "portfolio_value": 100, "portfolio_value_dollars": "1.0010",
    }
    row = {**_event_row("E", "0.0011"), "realized_pnl_dollars": "0", "fees_paid_dollars": "-0.0001"}
    patched_client.get_positions.return_value = {"event_positions": [row], "cursor": ""}
    out = await server.status()
    assert out["equity"] == out["portfolio"] == 1.001
    assert out["active_positions"] == [
        {"event": "E", "exposure": 0.0011, "cost": None, "realized_pnl": 0.0, "fees": -0.0001},
    ]


@pytest.mark.parametrize("balance, rows", [
    ({"balance": 100}, []),
    ({"balance": 100, "portfolio_value": 20}, [_event_row("A"), _event_row("A")]),
    ({"balance": 100, "portfolio_value": 20}, [_event_row("A", "NaN")]),
])
async def test_status_refuses_inconsistent_money_or_ambiguous_events(patched_client, balance, rows):
    patched_client.get_balance.return_value = balance
    patched_client.get_positions.return_value = {"event_positions": rows, "cursor": ""}
    with pytest.raises(ValueError):
        await server.status()
    patched_client.close.assert_awaited_once()


@pytest.mark.parametrize("reply", [
    {}, {"event_positions": []}, {"event_positions": None, "cursor": ""},
    {"event_positions": [], "cursor": "", "success": False},
    {"event_positions": [{"error": "omit-this"}], "cursor": ""},
])
async def test_status_raises_on_an_unreadable_reply(patched_client, reply):
    patched_client.get_balance.return_value = {"balance": 0, "portfolio_value": 0}
    patched_client.get_positions.return_value = reply

    with pytest.raises(RuntimeError, match="malformed event_positions page"):
        await server.status()


def test_main_keeps_log_lines_off_stdout():
    """stdout is the JSON-RPC channel, so a log line there corrupts the protocol."""
    code = (
        "import structlog\n"
        "import kalshi_toolbox.mcp_server as server\n"
        "server.mcp.run = lambda: structlog.get_logger('t').info('sentinel line')\n"
        "server.main()\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout == ""
    assert "sentinel line" in out.stderr
