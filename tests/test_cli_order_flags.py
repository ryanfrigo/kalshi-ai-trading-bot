"""Parse arguments only. No command, client or order should run here."""

import argparse

import pytest

from kalshi_toolbox.cli import build_parser

TRADE = ["trade", "--ticker", "EXAMPLE-A", "--side", "no", "--count", "1"]
ROUTES = [["run"], ["daily"], TRADE, ["close", "--ticker", "EXAMPLE-A"], ["close-all"]]


@pytest.mark.parametrize("command", ROUTES, ids=[row[0] for row in ROUTES])
@pytest.mark.parametrize("short", ["--l", "--li", "--liv"])
def test_orders_require_the_entire_live_switch(command, short):
    parser = build_parser()
    with pytest.raises(SystemExit) as error:
        parser.parse_args([*command, short])
    assert error.value.code == 2


@pytest.mark.parametrize("command", ROUTES, ids=[row[0] for row in ROUTES])
def test_explicit_switch_and_preview_default(command):
    parser = build_parser()
    assert parser.parse_args(command).live is False
    assert parser.parse_args([*command, "--live"]).live is True


@pytest.mark.parametrize("args", [
    ["close-all", "--live", "--y"], ["close-all", "--live", "--ye"],
    [*TRADE, "--override", "--live"], [*TRADE, "--overri", "--live"],
    ["run", "--loo", "--live"], ["run", "--safe", "--live"],
])
def test_shortcuts_cannot_select_confirmation_or_change_an_operation(args):
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(args)
    assert error.value.code == 2


def test_all_order_parsers_require_exact_long_options():
    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    live = {name for name, p in sub.choices.items() if "--live" in p._option_string_actions}
    assert live == {args[0] for args in ROUTES}
    assert all(not sub.choices[name].allow_abbrev for name in live)
