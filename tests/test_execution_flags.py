"""Exercise direct Python and registered MCP tools on an in-memory HTTP transport."""

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from kalshi_toolbox import mcp_server as server
from kalshi_toolbox.agent.toolbelt import close_position, place_guarded_order
from tests import test_mcp_mutating as exchange

ex = exchange.ex
_journal_lines = exchange._journal_lines


@pytest.mark.parametrize("name", ["trade", "close"])
@pytest.mark.parametrize("value", ["false", "true", "1", 1, 0, None, {}, []])
async def test_python_confirm_rejects_non_boolean_values(ex, name, value):
    if name == "close":
        ex.positions["T-A"] = "4.00"
    terms = dict(ticker="T-A", count=1, confirm=value)
    if name == "trade":
        terms.update(side="yes")
    out = await getattr(server, name)(**terms)
    assert out["ok"] is False
    assert ex.log == [] and not _journal_lines()


@pytest.mark.parametrize("name", ["trade", "close"])
@pytest.mark.parametrize("patch", [
    {"confirm": "true"}, {"confirm": "false"}, {"confirm": 0}, {"confirm": None}, {"confirm": "yes"}, {"confirm": 1}, {"confirm": "1"},
    {"count": "2"}, {"count": True}, {"count": 2.0}, {"price": "0.42"}, {"price": False},
])
async def test_registered_tools_do_not_coerce_sensitive_inputs(ex, name, patch):
    if name == "close":
        ex.positions["T-A"] = "4.00"
    terms = {"ticker": "T-A", "count": 1, "confirm": True, **patch}
    if name == "trade":
        terms.update(side="yes")
    with pytest.raises(ToolError):
        await server.mcp.call_tool(name, terms)
    assert ex.log == [] and not _journal_lines()


@pytest.mark.parametrize("name", ["trade", "close"])
async def test_registered_boolean_control_reaches_recording_exchange_once(ex, name):
    if name == "close":
        ex.positions["T-A"] = "4.00"
    terms = dict(ticker="T-A", count=1, confirm=True)
    if name == "trade":
        terms.update(side="yes")
    await server.mcp.call_tool(name, terms)
    assert len(ex.posts) == 1 and len(_journal_lines()) == 1


@pytest.mark.parametrize("dry", ["false", "", 0, 1, None, [], {}])
async def test_direct_helpers_require_real_boolean_dry(ex, dry):
    ex.positions["T-A"] = "4.00"
    buy = await server._with_client(lambda c: place_guarded_order(
        c, "T-A", "yes", 1, dry=dry))
    sell = await server._with_client(lambda c: close_position(c, "T-A", count=1, dry=dry))
    assert not buy["ok"] and not sell["ok"]
    assert ex.log == [] and not _journal_lines()


@pytest.mark.parametrize("fields", [
    {"override_policy": "false"}, {"override_policy": 1}, {"override_policy": None},
    {"count": 1.5}, {"count": True}, {"count": "1"}, {"est_prob": True},
    {"est_prob": -0.1}, {"est_prob": 75}, {"est_prob": float("nan")},
    {"type_": "LIMIT?"}, {"type_": None}, {"expiration_ts": False},
])
async def test_invalid_buy_terms_refused_before_reads(ex, fields):
    terms = {"ticker": "T-A", "side": "yes", "count": 1, "dry": False, **fields}
    out = await server._with_client(lambda c: place_guarded_order(c, **terms))
    assert not out["ok"]
    assert ex.log == [] and not _journal_lines()


@pytest.mark.parametrize("flag", ["true", 1, 0, None])
async def test_policy_override_cannot_be_coerced(ex, flag):
    with pytest.raises(ToolError):
        await server.mcp.call_tool("trade", {
            "ticker": "T-A", "side": "yes", "count": 1, "confirm": True, "override_policy": flag,
        })
    assert not ex.log and not _journal_lines()


@pytest.mark.parametrize("flag", ["false", 1, None])
async def test_local_write_flag_must_be_a_boolean(ex, flag):
    with pytest.raises(ToolError):
        await server.mcp.call_tool("learnings", {"dry": flag})
    assert (await server.learnings(dry=flag))["ok"] is False
    assert not ex.log and not _journal_lines()


@pytest.mark.parametrize("change", [
    {"require_flat": "false"}, {"require_flat": None}, {"require_flat": 1},
    {"min_net_edge_cents": "5"}, {"min_net_edge_cents": 5.0}, {"min_net_edge_cents": True},
])
async def test_registered_trade_rejects_mistyped_entry_conditions(ex, change):
    args = dict(ticker="T-A", side="yes", count=1, confirm=True, est_prob=0.60, **change)
    with pytest.raises(ToolError):
        await server.mcp.call_tool("trade", args)
    assert not ex.log and not _journal_lines()


async def test_mcp_entry_conditions_reach_the_order_guard(ex):
    terms = dict(ticker="T-A", side="yes", count=5, require_flat=True, min_net_edge_cents=5)
    ex.positions["T-A"] = "0.01"
    busy = await server.trade(**terms, est_prob=0.60, confirm=True)
    assert not busy["ok"] and busy["reason"] == "existing_exposure"
    ex.positions.clear()
    small = await server.trade(**terms, est_prob=0.5699, confirm=True)
    assert not small["ok"] and small["reason"] == "edge_below_minimum"
    preview = await server.trade(**terms, est_prob=0.57)
    assert preview["ok"] and preview["dry"]
    assert not ex.posts and not _journal_lines()
    await server.mcp.call_tool("trade", dict(**terms, est_prob=0.57, confirm=True))
    assert len(ex.posts) == len(_journal_lines()) == 1
