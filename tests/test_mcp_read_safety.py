"""Local-only fault injection for the account server. All data is invented."""

import asyncio
import logging
from unittest.mock import AsyncMock, Mock, patch

from mcp.server.fastmcp.exceptions import ToolError
import pytest
import structlog

from kalshi_toolbox import mcp_server as server, review_server

MARKER = "PRIVATE_FIXTURE_42"
READS = ["brief", "status", "settle", "learnings", "edge", "policy", "hunt"]


@pytest.fixture(autouse=True)
def local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("name", READS)
async def test_connection_failures_do_not_reveal_private_context(name):
    with patch("kalshi_toolbox.clients.kalshi_client.KalshiClient", side_effect=OSError(MARKER)):
        with pytest.raises(ToolError) as caught:
            await server.mcp.call_tool(name, {})
    message = str(caught.value)
    assert MARKER not in message
    assert "unavailable" in message.lower()
    if name == "settle":
        assert "check" in message.lower() and "local" in message.lower()


@pytest.mark.parametrize("name", ["learnings", "edge", "policy"])
async def test_journal_read_failure_is_private_even_after_client_shutdown(name):
    with (
        patch.object(server, "_with_client", new=AsyncMock(return_value=[])),
        patch("kalshi_toolbox.agent.journal.load_journal", side_effect=ValueError(MARKER)),
    ):
        with pytest.raises(ToolError) as caught:
            await server.mcp.call_tool(name, {})
    assert MARKER not in str(caught.value)
    assert "unavailable" in str(caught.value).lower()


@pytest.mark.parametrize("name", ["settle", "learnings"])
async def test_failed_writer_reports_uncertainty_and_does_not_repeat(name):
    fake = AsyncMock()
    target = "settle.record_settlements" if name == "settle" else "learnings.append_learnings"
    with (
        patch("kalshi_toolbox.clients.kalshi_client.KalshiClient", return_value=fake),
        patch("kalshi_toolbox.agent.settle.fetch_settlements", new=AsyncMock(return_value=[])),
        patch("kalshi_toolbox.agent.journal.load_journal", return_value=[]),
        patch("kalshi_toolbox.agent." + target, side_effect=OSError(MARKER)) as writer,
    ):
        with pytest.raises(ToolError) as caught:
            await server.mcp.call_tool(name, {} if name == "settle" else {"dry": False})
    message = str(caught.value)
    assert MARKER not in message and "before retry" in message.lower()
    writer.assert_called_once()
    fake.close.assert_awaited_once()


@pytest.mark.parametrize("name", READS)
async def test_cancellation_propagates_unchanged(name):
    with patch.object(server, "_with_client", new=AsyncMock(side_effect=asyncio.CancelledError)):
        with pytest.raises(asyncio.CancelledError):
            await getattr(server, name)()


@pytest.mark.parametrize("module", [server, review_server])
def test_protocol_output_has_no_client_events_or_request_urls(module, monkeypatch):
    install = Mock()
    level = Mock()
    monkeypatch.setattr(structlog, "configure", install)
    monkeypatch.setattr(logging.getLogger("httpx"), "setLevel", level)

    def start():
        install.assert_called_once()
        (processor,) = install.call_args.kwargs["processors"]
        with pytest.raises(structlog.DropEvent):
            processor(None, "info", {"event": MARKER})
        level.assert_called_once_with(logging.WARNING)

    monkeypatch.setattr(module.mcp, "run", start)
    module._run()


@pytest.mark.parametrize(
    "key,value",
    [
        ("top", -1),
        ("top", 0),
        ("top", 51),
        ("top", True),
        ("top", 2.0),
        ("top", "2"),
        ("books", 1),
        ("books", "true"),
        ("books", "false"),
        ("books", None),
    ],
)
async def test_invalid_scan_options_cannot_fan_out_requests(key, value):
    with patch.object(server, "_with_client", new=AsyncMock(return_value={})) as client:
        with pytest.raises(ToolError):
            await server.mcp.call_tool("hunt", {key: value})
        with pytest.raises(ValueError):
            await server.hunt(**{key: value})
        client.assert_not_called()


@pytest.mark.parametrize("value", [0, -1, 501, False, True, "5", 1.0])
async def test_invalid_history_limits_do_not_read_the_database(value):
    with patch("kalshi_toolbox.agent.history.history") as read:
        with pytest.raises(ToolError):
            await server.mcp.call_tool("history", {"limit": value})
        read.assert_not_called()


async def test_request_limits_in_discovery_match_enforcement():
    tools = {tool.name: tool for tool in await server.mcp.list_tools()}
    for name, field, limit, default in [("hunt", "top", 50, 25), ("history", "limit", 500, 50)]:
        schema = tools[name].inputSchema["properties"][field]
        assert schema["type"] == "integer" and schema["default"] == default
        assert (schema.get("minimum"), schema.get("maximum")) == (1, limit)


@pytest.mark.parametrize("top,books", [(1, True), (25, True), (50, True), (50, False)])
async def test_scan_preserves_the_requested_bound_per_list(top, books):
    fake = AsyncMock()
    rows = [{"reference": i} for i in range(100)]
    with (
        patch("kalshi_toolbox.clients.kalshi_client.KalshiClient", return_value=fake),
        patch("kalshi_toolbox.data.scan.fetch_events", new=AsyncMock(return_value=[])),
        patch("kalshi_toolbox.data.scan.scan", return_value=(rows, rows)),
        patch("kalshi_toolbox.data.scan.enrich", new=AsyncMock()) as read,
    ):
        result = await server.hunt(top=top, books=books)
    assert len(result["longshot_no"]) == len(result["directional"]) == top
    assert read.await_count == (2 if books else 0)
    assert all(call.args[1] == rows[:top] for call in read.await_args_list)
    fake.close.assert_awaited_once()
