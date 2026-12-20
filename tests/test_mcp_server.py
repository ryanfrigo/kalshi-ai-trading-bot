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
READ_ONLY = {"brief", "edge", "policy", "status", "scores", "history", "hunt"}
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


def test_documented_write_access_matches_client_discovery():
    from pathlib import Path

    guide = (Path(__file__).resolve().parents[1] / "docs" / "MCP.md").read_text(encoding="utf-8")
    table = guide.split("## Tools\n", 1)[1].strip().split("\n\n", 1)[0]
    rows = [line.split("|") for line in table.splitlines()[2:]]
    access = {row[1].strip(" `"): row[2].strip(" *") for row in rows}
    assert access.keys() == EXPECTED_TOOLS
    assert {name for name, kind in access.items() if kind == "read-only"} == READ_ONLY
    assert {name for name, kind in access.items() if kind == "local write"} == {"settle", "learnings"}
    assert {name for name, kind in access.items() if kind == "mutating"} == MUTATING


def test_client_discovery_accounts_for_local_writes_even_with_a_dry_default():
    tools = {tool.name: tool for tool in _list_tools()}
    assert {name for name, tool in tools.items() if tool.annotations.readOnlyHint} == READ_ONLY
    for name in ("settle", "learnings"):
        tool = tools[name]
        assert tool.annotations.readOnlyHint is False
        assert tool.annotations.openWorldHint is True
        assert tool.annotations.idempotentHint is False
        assert "local" in tool.description
    assert tools["settle"].annotations.destructiveHint is False
    assert tools["learnings"].annotations.destructiveHint is True
    assert tools["learnings"].inputSchema["properties"]["dry"]["default"] is True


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


@pytest.mark.parametrize("tool", ["trade", "close"])
@pytest.mark.parametrize("confirm", [False, True])
@pytest.mark.parametrize("problem", ["local", "http", "blocked"])
async def test_order_errors_do_not_repeat_private_details(tool, confirm, problem):
    from mcp.server.fastmcp.exceptions import ToolError
    from kalshi_toolbox.clients.kalshi_client import KalshiAPIError, KalshiOrderBlocked

    private = "example private file or provider text"
    failure = {
        "local": PermissionError(private),
        "http": KalshiAPIError(private, status_code=404),
        "blocked": KalshiOrderBlocked("RISK_HALT: MANUAL_HALT " + private),
    }[problem]
    args = {"ticker": "TEST", "confirm": confirm}
    if tool == "trade":
        args.update(side="yes", count=1)
    with patch.object(server, "_with_client", AsyncMock(side_effect=failure)) as invoke:
        with pytest.raises(ToolError) as denied:
            await server.mcp.call_tool(tool, args)
    text = str(denied.value)
    assert private not in text
    assert ("MANUAL_HALT" if problem == "blocked" else "unavailable") in text
    if problem == "http":
        assert "404" in text
    if problem != "blocked" and confirm:
        assert "reconcile" in text.lower()
    invoke.assert_awaited_once()


@pytest.mark.parametrize("value", [None, "true", "yes", "false", 1, 0])
@pytest.mark.parametrize("tool", ["trade", "close"])
async def test_non_boolean_confirmations_cannot_select_execution(tool, value, patched_client):
    from mcp.server.fastmcp.exceptions import ToolError

    call = getattr(server, tool)
    args = {"ticker": "TEST", "confirm": value}
    if tool == "trade":
        args.update(side="yes", count=1)
    with patch.object(server, "_with_client", AsyncMock()) as start:
        assert (await call(**args))["ok"] is False
        with pytest.raises(ToolError):
            await server.mcp.call_tool(tool, args)
        start.assert_not_awaited()


@pytest.mark.parametrize("changes", [
    {"override_policy": "true"}, {"count": True}, {"count": "1"},
    {"price": True}, {"est_prob": True}, {"max_position_pct": True}
])
async def test_no_string_override_or_boolean_amounts_reach_a_client(changes):
    from mcp.server.fastmcp.exceptions import ToolError

    args = {"ticker": "TEST", "side": "yes", "count": 1, "confirm": True, **changes}
    with patch.object(server, "_with_client", AsyncMock()) as start:
        with pytest.raises(ToolError):
            await server.mcp.call_tool("trade", args)
        start.assert_not_awaited()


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
    return {
        "event_ticker": event, "event_exposure_dollars": exposure,
        "total_cost_dollars": exposure, "total_cost_shares_fp": "4.00",
        "realized_pnl_dollars": "0.00", "fees_paid_dollars": "0.01",
    }


def _status_page(ticker, rows, cursor=""):
    return {
        "event_positions": rows,
        "market_positions": [{"ticker": ticker, "position_fp": "4.00"}],
        "cursor": cursor,
    }


async def test_status_follows_the_positions_cursor(patched_client):
    pages = {
        None: _status_page("P1-A", [_event_row("P1")], "next"),
        "next": _status_page("P2-B", [_event_row("P2", "2.50"), _event_row("FLAT", "0")]),
    }
    patched_client.get_balance.return_value = {"balance": 1_000, "portfolio_value": 350}
    patched_client.get_positions.side_effect = lambda cursor=None, **_: pages[cursor]

    out = await server.status()

    assert [p["event"] for p in out["active_positions"]] == ["P1", "P2"]
    assert out["active_positions"][1]["exposure"] == 2.5
    assert out["equity"] == 13.5
    assert out["open_market_count"] == 2


async def test_status_raises_on_a_failed_later_page(patched_client):
    def page(cursor=None, **_):
        if cursor:
            raise ConnectionError("down")
        return _status_page("P1-A", [_event_row("P1")], "next")

    patched_client.get_balance.return_value = {"balance": 0, "portfolio_value": 0}
    patched_client.get_positions.side_effect = page

    with pytest.raises(ConnectionError):  # a partial list would read as the whole book
        await server.status()
    patched_client.close.assert_awaited_once()


async def test_status_raises_on_an_unreadable_reply(patched_client):
    patched_client.get_balance.return_value = {"balance": 0, "portfolio_value": 0}
    patched_client.get_positions.return_value = {}

    with pytest.raises(RuntimeError, match="Portfolio status unavailable"):
        await server.status()
