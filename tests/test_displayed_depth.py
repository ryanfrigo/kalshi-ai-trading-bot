"""All quotes and responses here are synthetic."""

import json
import os
from datetime import timedelta
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox.cli import build_parser
from kalshi_toolbox.data.corpus import checked_snapshot, read_day, write_capture
from kalshi_toolbox.data.outcomes import save_outcomes
from kalshi_toolbox.data.scan import fetch_events
from kalshi_toolbox.sim import SimExchange, commands, format_report, replay, summarize
from kalshi_toolbox.sim.evidence import concentration
from kalshi_toolbox.sim.review import render_review
from kalshi_toolbox.utils.pagination import PaginationError
from tests.test_sim import T0, buy_yes, outcome, row, write_day
from tests.test_strategy_review import payload


def quotes(**changes):
    return {
        **row(),
        "event_ticker": "PRIVATE",
        "yes_ask_size_fp": "3.99",
        "yes_bid_size_fp": "2.50",
        **changes,
    }


@pytest.mark.parametrize("side,expected,price", [("yes", 3, 40), ("no", 2, 62)])
async def test_rest_of_size_cannot_fill_or_be_charged(side, expected, price):
    def forecast(_):
        return {"side": side, "est_prob": 0.8, "count": 10}

    result = await replay(
        [(T0, [quotes()])], forecast, {"M-1": outcome(int(side == "yes"))}, require_depth=True
    )
    s = summarize(result)
    assert s["depth_checked"] == s["depth_limited"] == s["fills"] == 1
    assert s["depth_missing"] == 0 and s["settled_contracts"] == expected
    assert s["fees"] == (0.06 if side == "yes" else 0.04)
    assert s["closed_pnl"] == pytest.approx((100 - price) * expected / 100 - s["fees"])
    assert s["end_equity"] == round(s["start_cash"] + s["closed_pnl"], 2)
    assert "Displayed size required" in format_report(s)
    html = render_review([(result, s)])
    assert "PRIVATE" not in html
    assert payload(html)["runs"][0]["requireDepth"] == 1


@pytest.mark.parametrize("bad", [None, -1, 3, True, "NaN", "1e2", "2.999", ""])
async def test_bad_or_missing_size_cannot_imply_unlimited_fills(bad):
    bad_row = quotes(yes_ask_size_fp=bad)
    result = await replay([(T0, [bad_row])], buy_yes, require_depth=True)
    s = summarize(result)
    assert not s["fills"] and s["depth_missing"] == 1
    assert s["coverage_flags"] == ["depth_missing", "no_fills"]
    assert not result.fees and result.end_cash == 1000


@pytest.mark.parametrize(
    "bad", [{"no_bid": 0.62}, {"no_ask": 0.56}, {"yes_ask": 0.35, "no_bid": 0.65}]
)
async def test_crossed_or_inconsistent_quotes_cannot_fill(bad):
    s = summarize(await replay([(T0, [quotes(**bad)])], buy_yes, require_depth=True))
    assert s["depth_missing"] == 1 and not s["fills"]


@pytest.mark.parametrize("size", ["0.00", "0.99"])
async def test_no_whole_contract_available_is_distinct_from_missing_data(size):
    result = await replay([(T0, [quotes(yes_ask_size_fp=size)])], buy_yes, require_depth=True)
    assert result.depth_limited == 1 and not result.depth_missing
    assert result.refused["no_fill"] == 1 and not result.entries


@pytest.mark.parametrize(
    "size,status,filled",
    [("0.00", "canceled", "0.00"), ("3.99", "canceled", "3.00"), ("10.00", "executed", "10.00")],
)
async def test_replay_never_rests_the_unfilled_remainder(size, status, filled):
    ex = SimExchange(require_depth=True)
    ex.load_day(T0, [quotes(yes_ask_size_fp=size)])
    response = await ex.place_order(ticker="M-1", side="yes", action="buy", count=10, yes_price=40)
    assert response["order"]["status"] == status
    assert response["order"]["fill_count_fp"] == filled
    assert response["order"]["remaining_count_fp"] == "0.00"
    assert (await ex.get_orders())["orders"] == []


async def test_do_not_consume_size_on_a_miss_or_reuse_a_bid_for_a_complementary_order():
    ex = SimExchange(require_depth=True)
    ex.load_day(T0, [quotes()])
    order = dict(ticker="M-1", side="yes", action="buy", count=10)
    await ex.place_order(**order, type_="market", yes_price=39)
    assert ex.depth_checked == 0 and not ex.positions
    await ex.place_order(**order, yes_price=40)
    assert ex.positions["M-1"]["count"] == 3
    book = (await ex.get_orderbook("M-1"))["orderbook_fp"]
    assert book["no_dollars"] == [] and book["yes_dollars"] == [["0.38", "2.00"]]
    await ex.place_order(ticker="M-1", side="yes", action="sell", count=10, yes_price=38)
    assert ex.positions["M-1"]["count"] == 1
    await ex.place_order(**order, yes_price=40)
    assert ex.positions["M-1"]["count"] == 1
    ex.load_day(T0 + timedelta(days=1), [quotes()])
    await ex.place_order(**order, yes_price=40)
    assert ex.positions["M-1"]["count"] == 4


async def test_hitting_same_level_via_sell_and_opposite_buy_cannot_consume_twice():
    ex = SimExchange(require_depth=True)
    ex.load_day(T0, [quotes()])
    await ex.place_order(ticker="M-1", side="no", action="buy", count=2, no_price=62)
    await ex.place_order(ticker="M-1", side="no", action="sell", count=2, no_price=60)
    assert not ex.positions
    await ex.place_order(ticker="M-1", side="yes", action="buy", count=10, yes_price=40)
    assert ex.positions["M-1"]["count"] == 1


def test_backtest_without_sizes_discloses_mode_and_refuses_to_infer_depth(tmp_path, monkeypatch):
    write_day(tmp_path, 0, [row()])
    save_outcomes(tmp_path / "outcomes.jsonl", {"M-1": outcome(1)})
    monkeypatch.setattr(commands, "load_decide", lambda _: buy_yes)
    args = build_parser().parse_args(
        [
            "backtest",
            "--strategy",
            "example.py",
            "--corpus",
            str(tmp_path),
            "--require-depth",
            "--no-fetch",
            "--json",
        ]
    )
    assert args.require_depth
    for enabled, fills in [(True, 0), (False, 1)]:
        out = []
        assert (
            commands.run_backtest(
                args.strategy,
                args.corpus,
                fetch=False,
                as_json=True,
                out=out.append,
                require_depth=enabled,
            )
            == 0
        )
        s = json.loads(out[0])["summary"]
        assert s["require_depth"] is enabled
        assert s["fills"] == fills and s["depth_missing"] == int(enabled)
        assert ("depth_missing" in s["coverage_flags"]) == enabled


def test_exclusion_groups_net_related_contracts_and_days_independently():
    trades = [
        {"opened": T0, "pnl": 10.01, "event_ticker": "A"},
        {"opened": T0, "pnl": -1.01, "event_ticker": "B"},
        {"opened": T0 + timedelta(days=1), "pnl": -9.01, "event_ticker": "A"},
        {"opened": T0 + timedelta(days=1), "pnl": 5.01, "event_ticker": "C"},
    ]
    assert concentration(trades) == {
        "closed_days": 2,
        "closed_events": 3,
        "pnl_ex_best_day": -4.0,
        "pnl_ex_best_event": -0.01,
    }
    trades[-1].pop("event_ticker")
    assert concentration(trades)["pnl_ex_best_event"] is None
    assert concentration(trades)["closed_events"] is None
    assert concentration(trades)["pnl_ex_best_day"] == -4
    assert concentration(trades[:1])["pnl_ex_best_event"] is None


def test_round_trip_preserves_size_strings_and_parent_and_protects_previous_capture(tmp_path):
    path = tmp_path / "corpus" / "markets_20300101.jsonl.gz"
    from tests.test_capture_corpus import _market

    market = _market(
        "ONE", yes_ask_size_fp="1.50", yes_bid_size_fp="0.00", close_time="2030-04-01T00:00:00Z"
    )
    event = {"event_ticker": "PARENT", "markets": [market]}
    rows = checked_snapshot([event], T0.isoformat())
    assert write_capture(path, rows, force=False)
    assert read_day(path) == (T0, rows)
    assert rows[0]["event_ticker"] == "PARENT"
    assert rows[0]["yes_ask_size_fp"] == "1.50"
    assert rows[0]["yes_bid_size_fp"] == "0.00"
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0
    assert not write_capture(path, [{}], force=False)
    with pytest.raises(ValueError):
        write_capture(path, [dict(rows[0], last=float("nan"))], force=True)
    assert read_day(path) == (T0, rows)
    assert write_capture(path, [dict(rows[0], last=0.4)], force=True)
    assert read_day(path)[1][0]["last"] == 0.4


@pytest.mark.parametrize(
    "event",
    [
        {},
        {"markets": None},
        {"markets": [None]},
        {"markets": [{"ticker": " "}]},
        {"markets": [{"ticker": "A"}, {"ticker": "A"}]},
    ],
)
def test_new_partial_or_duplicate_capture_is_rejected(event):
    with pytest.raises(PaginationError):
        checked_snapshot([event], T0.isoformat())


@pytest.mark.parametrize(
    "pages",
    [
        [{"events": [{}], "cursor": "more"}, {}],
        [{"events": [{}], "cursor": "more"}, {"events": [], "cursor": "more"}],
        [{"events": [{}], "cursor": "more"}, {"events": [{}], "cursor": "next"}],
    ],
)
async def test_truncated_or_looping_feed_never_returns_a_partial_capture(pages):
    client = AsyncMock()
    client._make_authenticated_request.side_effect = pages
    with pytest.raises(PaginationError):
        await fetch_events(client, max_pages=2)


async def test_read_to_last_page_even_if_an_intermediate_page_is_empty():
    client = AsyncMock()
    client._make_authenticated_request.side_effect = [
        {"events": [], "cursor": "more"},
        {"events": [{"markets": []}]},
    ]
    assert await fetch_events(client, max_pages=2) == [{"markets": []}]
    assert client._make_authenticated_request.await_args.kwargs["params"]["cursor"] == "more"
