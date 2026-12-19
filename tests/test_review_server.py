"""The review server is an independent allowlist, even for an untrusted client."""

import json
from unittest.mock import AsyncMock

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from kalshi_toolbox import cli, review_server
from kalshi_toolbox.agent import checkup
from kalshi_toolbox.utils.fees import review_quote


async def test_only_two_review_tools_and_no_confirmation_surface():
    tools = await review_server.mcp.list_tools()
    assert {t.name for t in tools} == {"quote", "checkup"}
    for tool in tools:
        assert tool.annotations.readOnlyHint
        assert "confirm" not in tool.inputSchema["properties"]
    for name in ["trade", "close", "cancel", "brief", "status", "learnings", "settle"]:
        with pytest.raises(ToolError):
            await review_server.mcp.call_tool(name, {"confirm": True})


async def test_checkup_only_returns_fixed_codes(monkeypatch):
    for fake in [
        AsyncMock(return_value=["private"]),
        AsyncMock(side_effect=RuntimeError("private")),
    ]:
        monkeypatch.setattr(checkup, "run_checkup", fake)
        assert await review_server.checkup() == {
            "review_required": True,
            "issues": ["account_read"],
        }
    monkeypatch.setattr(checkup, "run_checkup", AsyncMock(return_value=["history"]))
    assert await review_server.checkup() == {"review_required": True, "issues": ["history"]}


def test_cli_and_mcp_same_estimate_no_connection_or_files(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "kalshi_toolbox.clients.kalshi_client.KalshiClient",
        lambda: pytest.fail("no account needed"),
    )
    args = cli.build_parser().parse_args(
        ["quote", "--price-cents", "40", "--contracts", "10", "--json"]
    )
    args.func(args)
    r = json.loads(capsys.readouterr().out)
    assert r == review_server.quote(40, 10)
    assert r["estimated_fee_cents"] == 17
    assert r["base"] == {
        "extra_cents_per_contract": 0,
        "break_even_pct": 41.7,
        "win_pnl_cents": 583,
        "loss_pnl_cents": -417,
    }
    assert r["stressed"]["break_even_pct"] == 42.7
    args.json = False
    args.func(args)
    assert "42.70%" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_break_even_rounds_up_and_can_be_unattainable():
    assert review_quote(50, 3)["base"]["break_even_pct"] == 52
    assert review_quote(10, 3)["base"]["break_even_pct"] == 10.67
    costly = review_quote(99, 1)["stressed"]
    assert costly["break_even_pct"] == 101 and costly["win_pnl_cents"] == -1


@pytest.mark.parametrize(
    "inputs",
    [
        (True,),
        (0,),
        (100,),
        (0.42,),
        (40, 1.2),
        (40, 0),
        (40, 1_000_001),
        (40, 10, -1),
        (40, 10, 101),
    ],
)
def test_quote_rejects_bad_units_and_counts(inputs):
    with pytest.raises(ValueError):
        review_quote(*inputs)


async def test_mcp_does_not_coerce_boolean_to_one_cent():
    with pytest.raises(ToolError):
        await review_server.mcp.call_tool("quote", {"price_cents": True})
