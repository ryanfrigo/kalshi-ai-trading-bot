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
    assert len(EXAMPLES) == 5


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_example_parses_and_imports_only_real_names(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("kalshi_toolbox"):
            module = __import__(node.module, fromlist=["_"])
            for alias in node.names:
                assert hasattr(module, alias.name), f"{path.name}: {node.module}.{alias.name}"


def test_only_the_guarded_order_example_can_place_an_order():
    for path in EXAMPLES:
        text = path.read_text()
        assert ".place_order(" not in text and ".cancel_order(" not in text, path.name
        if "place_guarded_order(" in text:
            assert path.name == "03_guarded_order.py"
            assert "dry=not args.live" in text


def test_readme_cli_commands_exist():
    readme = (REPO / "README.md").read_text()
    sub = next(a for a in build_parser()._actions if a.dest == "command")
    commands = set(sub.choices)
    named = set(re.findall(r"python cli\.py ([a-z-]+)", readme))
    assert named and named <= commands, named - commands
    table = set(re.findall(r"`([a-z-]+)`", readme.split("## Use it from the command line")[1]
                           .split("## Use it from an agent")[0]))
    assert commands <= table | named, commands - (table | named)


def test_readme_paths_exist():
    readme = (REPO / "README.md").read_text()
    for token in re.findall(r"`((?:kalshi_toolbox|examples|scripts|docs|tests|\.claude)/[\w./-]+)`", readme):
        assert (REPO / token).exists(), token
