"""The public toolbox surface: root exports, get_events, examples, README commands."""
import ast
import re
from pathlib import Path

import pytest

import kalshi_toolbox
from kalshi_toolbox.cli import build_parser
from kalshi_toolbox.clients.kalshi_client import KalshiClient

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = sorted((REPO / "examples").glob("*.py"))


@pytest.mark.parametrize("name", kalshi_toolbox.__all__)
def test_every_root_export_resolves(name):
    assert getattr(kalshi_toolbox, name) is not None


def test_unknown_root_attribute_raises():
    with pytest.raises(AttributeError):
        kalshi_toolbox.no_such_tool


async def test_get_events_builds_the_request():
    client = object.__new__(KalshiClient)
    seen = {}

    async def fake(method, endpoint, params=None, **kw):
        seen.update(method=method, endpoint=endpoint, params=params)
        return {"events": [], "cursor": ""}

    client._make_authenticated_request = fake
    out = await client.get_events(status="open", limit=50, cursor="abc", with_nested_markets=True)
    assert out == {"events": [], "cursor": ""}
    assert seen == {
        "method": "GET",
        "endpoint": "/trade-api/v2/events",
        "params": {"limit": 50, "cursor": "abc", "status": "open", "with_nested_markets": "true"},
    }


async def test_get_events_omits_unset_filters():
    client = object.__new__(KalshiClient)
    seen = {}

    async def fake(method, endpoint, params=None, **kw):
        seen["params"] = params
        return {}

    client._make_authenticated_request = fake
    await client.get_events()
    assert seen["params"] == {"limit": 100}


def test_examples_exist():
    assert len(EXAMPLES) == 7


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_example_parses_and_imports_only_real_names(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("kalshi_toolbox"):
            module = __import__(node.module, fromlist=["_"])
            for alias in node.names:
                assert hasattr(module, alias.name), f"{path.name}: {node.module}.{alias.name}"


def test_examples_that_place_orders_default_to_a_dry_run():
    placers = set()
    for path in EXAMPLES:
        text = path.read_text()
        assert ".place_order(" not in text and ".cancel_order(" not in text, path.name
        if "place_guarded_order(" in text:
            placers.add(path.name)
            assert 'add_argument("--live", action="store_true"' in text, path.name
            assert text.count("place_guarded_order(") == 1, path.name
            assert "dry=not args.live" in text or "dry=not live" in text, path.name
    assert placers == {"03_guarded_order.py", "06_custom_bot.py"}


def test_custom_bot_decide_rule(monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("custom_bot", REPO / "examples" / "06_custom_bot.py")
    bot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bot)

    cheap_yes = bot.decide("T", {"yes_ask": 0.04, "no_ask": 0.97}, 0.20)
    assert cheap_yes["side"] == "yes" and cheap_yes["price"] == 0.04 and cheap_yes["est_prob"] == 0.20
    cheap_no = bot.decide("T", {"yes_ask": 0.60, "no_ask": 0.42}, 0.30)
    assert cheap_no["side"] == "no" and cheap_no["est_prob"] == pytest.approx(0.70)
    assert bot.decide("T", {"yes_ask": 0.52, "no_ask": 0.50}, 0.50) is None      # no edge
    assert bot.decide("T", {"yes_ask": None, "no_ask": None}, 0.50) is None      # empty book
    assert bot.parse_watchlist(["kxa-1=0.1"]) == {"KXA-1": 0.1}
    with pytest.raises(SystemExit):
        bot.parse_watchlist(["KXA-1=2"])


@pytest.mark.parametrize("example", ["02_account_brief", "06_custom_bot"])
async def test_examples_stop_on_incomplete_private_snapshots(example, monkeypatch, capsys):
    import importlib.util
    from unittest.mock import AsyncMock

    spec = importlib.util.spec_from_file_location(example, REPO / "examples" / f"{example}.py")
    bot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bot)
    client = AsyncMock()
    monkeypatch.setattr(bot, "KalshiClient", lambda: client)
    monkeypatch.setattr(bot, "account_brief", AsyncMock(return_value={
        "equity": None, "cash": None, "governor": {"halted": True}, "read_errors": ["PRIVATE"]
    }))
    if example == "02_account_brief":
        await bot.main()
        client.close.assert_awaited_once()
    else:
        await bot.cycle(client, {"FIRST": 0.7}, live=False)
    message = capsys.readouterr().out
    assert "PRIVATE" not in message and "$" not in message
    client.get_orderbook.assert_not_awaited()
    client.place_order.assert_not_awaited()


def test_readme_cli_commands_exist():
    readme = (REPO / "README.md").read_text()
    sub = next(a for a in build_parser()._actions if a.dest == "command")
    commands = set(sub.choices)
    named = set(re.findall(r"python cli\.py ([a-z-]+)", readme))
    assert named and named <= commands, named - commands
    section = readme.split("## Use it from the command line")[1].split("## Use it from an agent")[0]
    # Every command needs its own entry in the first column, even when a
    # quickstart or another row also mentions it in an example.
    cells = re.findall(r"^\| ([^|]+) \|", section, re.MULTILINE)
    table = {name for cell in cells for name in re.findall(r"`([a-z-]+)`", cell)}
    assert commands == table


def test_readme_paths_exist():
    readme = (REPO / "README.md").read_text()
    for token in re.findall(r"`((?:kalshi_toolbox|examples|scripts|docs|tests|\.claude)/[\w./-]+)`", readme):
        assert (REPO / token).exists(), token
