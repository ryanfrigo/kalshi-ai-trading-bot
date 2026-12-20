"""Black-box checks for the standalone, no-keys strategy builder."""

import csv
import io
import os
from pathlib import Path
import subprocess
import sys

import pytest

from kalshi_toolbox.utils.fees import taker_fee
from kalshi_toolbox.workbench import Quote, Rule, decide, demo, fee, replay


BOOK = Quote(yes_ask=41, no_ask=63, yes_depth=3, no_depth=8)


def test_size_is_limited_by_shown_depth_and_limit_is_binding_even_after_a_move():
    decision = decide(BOOK, Rule("yes", limit=41, size=5))
    assert (decision.side, decision.filled, decision.fee, decision.reason) == ("yes", 3, 6, "partial")
    slipped = decide(BOOK, Rule("yes", limit=41, size=5, move=1))
    assert (slipped.filled, slipped.fee, slipped.reason) == (0, 0, "limit")
    assert decide(Quote(41, 63, 0, 8), Rule("yes")).reason == "empty"


def test_forecast_can_come_from_anywhere_but_may_never_select_size_or_price():
    rule = Rule("forecast", limit=75, size=2, min_edge=4, cost=1)
    # NO pays 100 when YES is false. Expected gain is 2 * (70 - 63) - 4 = 10.
    order = decide(BOOK, rule, 30)
    assert (order.side, order.filled, order.price, order.fee, order.cost) == ("no", 2, 63, 4, 1)
    assert decide(BOOK, rule, 31).filled == 2
    assert decide(BOOK, rule, 32).reason == "edge"
    assert decide(BOOK, rule, 55).side == "yes"
    assert decide(BOOK, rule, None).reason == "missing"
    with pytest.raises(ValueError):
        decide(BOOK, rule, {"yes": 30, "size": 500})


def test_scoring_uses_settled_side_and_charges_skipped_forecasts_once():
    rule = Rule("forecast", limit=75, size=2, min_edge=4, cost=1)
    entries = [(BOOK, 30, False), (BOOK, 40, True), (BOOK, None, False), (BOOK, 30, True)]
    rows = list(replay(entries, rule))
    assert [row.net for row in rows] == [69, -1, -1, -131]
    assert [row.total for row in rows] == [69, 68, 67, -64]
    assert [row.drawdown for row in rows] == [0, 1, 2, 133]
    assert not decide(BOOK, Rule("no", limit=80, cost=4)).cost
    assert decide(BOOK, Rule("yes", limit=80), 0) == decide(BOOK, Rule("yes", limit=80), 100)


def test_fee_agrees_with_toolkit_at_every_supported_price_and_size():
    for price in range(1, 100):
        for size in range(1, 21):
            assert fee(size, price) == round(100 * taker_fee(size, price / 100))


@pytest.mark.parametrize("bad", [False, 1.5, float("nan"), "70", -2, 101])
def test_boundary_rejects_ambiguous_or_out_of_range_inputs(bad):
    with pytest.raises(ValueError):
        decide(BOOK, Rule("forecast"), bad)
    with pytest.raises(ValueError):
        Rule("yes", size=bad)
    with pytest.raises(ValueError):
        Quote(bad, 90, 1, 1)


def test_invalid_book_rule_and_settlement_fail_closed():
    with pytest.raises(ValueError):
        Quote(40, 50, 1, 1)
    with pytest.raises(ValueError):
        Rule("live")
    with pytest.raises(ValueError):
        list(replay([(BOOK, 55, 1)], Rule("yes")))


def test_demo_is_repeatable_and_skips_do_not_change_the_sample():
    for seed in range(1, 7):
        original = list(demo(seed))
        assert len(original) == 48 and list(demo(seed)) == original
        assert all(r.net == 0 for r in replay(original, Rule("yes", limit=1)))
        assert [r.yes for r in replay(original, Rule("forecast"))] == [q[2] for q in original]


def test_download_runs_in_a_clean_directory_even_without_site_packages(tmp_path):
    source = Path(__file__).parents[1] / "kalshi_toolbox/workbench.py"
    standalone = tmp_path / "strategy.py"
    standalone.write_bytes(source.read_bytes())
    result = subprocess.run(
        [sys.executable, "-ISB", str(standalone), "--csv"], cwd=tmp_path,
        check=True, capture_output=True, text=True, env={"PATH": os.defpath}, timeout=10,
    )
    assert result.stderr == ""
    data = list(csv.DictReader(io.StringIO(result.stdout)))
    assert len(data) == 48 and int(data[-1]["total"]) == sum(int(row["net"]) for row in data)
    assert list(tmp_path.iterdir()) == [standalone]
