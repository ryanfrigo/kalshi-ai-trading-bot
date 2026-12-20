"""Research labels affect a policy, never account ownership or exchange fields."""

from pathlib import Path

import pytest

from kalshi_toolbox import cli, mcp_server as server
from kalshi_toolbox.agent import journal
from tests import test_mcp_mutating as exchange

ex = exchange.ex


def method_block():
    exchange._policy(blocks=[{"dimension": "method", "label": "manual", "reason": "fixture"}])


@pytest.mark.parametrize("confirm", [False, True])
async def test_missing_label_cannot_skip_method_blocks(ex, confirm):
    method_block()
    result = await server.trade("T-A", "yes", 1, confirm=confirm)
    assert not ex.posts
    assert not result["ok"] and result["reason"] == "method_required"


@pytest.mark.parametrize("confirm", [False, True])
@pytest.mark.parametrize("method", ["manual", "Manual", "MANUAL"])
async def test_method_is_checked_before_dispatch(ex, confirm, method):
    method_block()
    result = await server.trade("T-A", "yes", 1, method=method, confirm=confirm)
    assert not ex.posts and result["reason"] == "blocked_by_policy"


@pytest.mark.parametrize("method", ["", " ", "manual ", "\tmanual", "a\nb", 1, False, {}])
async def test_invalid_label_never_reaches_transport(ex, method):
    result = await server.trade("T-A", "yes", 1, method=method, confirm=True)
    assert not ex.posts and not result["ok"]


@pytest.mark.parametrize("override,method", [(True, "manual"), (False, "review")])
async def test_method_is_journaled_without_attributing_owner(ex, method, override):
    method_block()
    result = await server.trade("T-A", "yes", 1, method=method,
                                override_policy=override, confirm=True)
    assert result["ok"] and len(ex.posts) == 1
    assert "method" not in ex.posts[0]
    row, = journal.load_journal()
    assert row["method"] == method and row["strategy"] == "unassigned"
    if override:
        assert row["policy_note"]["overridden_block"]


@pytest.mark.parametrize("change", ["create", "replace", "remove"])
async def test_policy_change_during_market_read_refuses_to_send(ex, change, monkeypatch):
    gate = Path("data/runtime/edge_policy.json")
    if change != "create":
        exchange._policy()
    original = ex.handle

    def edit(request):
        if request.url.path.endswith("/markets/T-A"):
            if change == "remove":
                gate.unlink()
            else:
                method_block()
        return original(request)

    monkeypatch.setattr(ex, "handle", edit)
    result = await server.trade("T-A", "yes", 1, confirm=True)
    assert ex.posts == [] and not journal.load_journal()
    assert result["reason"] == "policy_changed"


def test_cli_propagates_guard_conditions(ex, capsys):
    import json

    args = cli.build_parser().parse_args([
        "trade", "--ticker", "T-A", "--side", "yes", "--count", "1", "--price", ".50",
        "--method", "lab", "--est-prob", ".56", "--require-flat", "--min-net-edge-cents", "5",
    ])
    args.func(args)
    assert json.loads(capsys.readouterr().out)["reason"] == "edge_below_minimum"
    method_block()
    args.method = "manual"
    args.func(args)
    assert json.loads(capsys.readouterr().out)["reason"] == "blocked_by_policy"
    ex.positions["T-A"] = "1.00"
    args.method = "lab"
    args.func(args)
    result = json.loads(capsys.readouterr().out)
    assert not result["ok"] and result["reason"] == "existing_exposure"
    assert not ex.posts and not journal.load_journal()


async def test_dangling_policy_link_is_not_an_absent_policy(ex):
    path = Path("data/runtime/edge_policy.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(path.parent / "missing")
    result = await server.trade("T-A", "yes", 1, confirm=True)
    assert not ex.posts and result["reason"] == "policy_unreadable"
