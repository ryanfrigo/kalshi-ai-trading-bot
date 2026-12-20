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


@pytest.mark.parametrize("route", [TRADE, ["close", "--ticker", "EXAMPLE-A"]])
@pytest.mark.parametrize("value", ["0.489999999999999999", ".5000000000000000001", "0.491",
                                   "1", "0", "NaN", "inf", "1e9999", "9e-9999"])
def test_limit_must_be_exact_before_float_conversion(route, value):
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args([*route, "--price", value])
    assert error.value.code == 2


@pytest.mark.parametrize("value", ["0.4900", ".49", "49e-2"])
def test_equivalent_whole_cent_spellings(value):
    assert build_parser().parse_args([*TRADE, "--price", value]).price == 0.49


@pytest.mark.parametrize("flag", ["--est-prob", "--max-pct"])
def test_float_conversion_cannot_round_terms_up_to_a_boundary(flag):
    with pytest.raises(SystemExit):
        build_parser().parse_args([*TRADE, flag, "0.569999999999999999"])


@pytest.mark.parametrize("minutes", ["0", "-1"])
def test_explicit_expiry_cannot_be_dropped_or_set_in_the_past(minutes):
    with pytest.raises(SystemExit):
        build_parser().parse_args([*TRADE, "--expires-min", minutes])
