"""Sub-cent price levels, fractional size and withdrawal of stale display quotes."""

from decimal import localcontext
from unittest.mock import AsyncMock

import pytest

from kalshi_toolbox import best_book
from kalshi_toolbox.data import scan


def snapshot(**sides):
    return {
        "orderbook_fp": {
            "yes_dollars": [["0.2375", "1.00"], ["0.39", "0.75"]],
            "no_dollars": [["0.59", "2.00"], ["0.5985", "0.01"]],
            **sides,
        }
    }


def test_subcent_prices_survive_complement_and_both_entry_points():
    assert scan.best_book is best_book
    assert best_book(snapshot()) == {
        "yes_ask": 0.4015,
        "no_ask": 0.61,
        "yes_bid": 0.39,
        "no_bid": 0.5985,
        "depth_yes": 2,
        "depth_no": 2,
    }
    for price in (1, 2, 15, 19, 1111, 2247, 4999, 9999):
        value = f"{price/10000:.4f}"
        book = best_book(snapshot(yes_dollars=[], no_dollars=[[value, "0.01"]]))
        assert book["yes_ask"] == (10000 - price) / 10000


def test_external_decimal_precision_cannot_round_a_quote_or_lock_the_book():
    with localcontext(prec=2):
        data = snapshot(yes_dollars=[["0.4014", "1"]])
        assert best_book(data)["yes_ask"] == 0.4015
        assert best_book(data)["no_ask"] == 0.5986


def test_empty_sides_can_never_supply_an_ask():
    for yes, no in (([], []), ([["0.40", "1"]], []), ([], [["0.40", "1"]])):
        book = best_book(snapshot(yes_dollars=yes, no_dollars=no))
        assert (book["yes_ask"] is None) == (not no)
        assert (book["no_ask"] is None) == (not yes)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        {},
        {"orderbook_fp": None},
        {"orderbook_fp": {}},
        {"orderbook_fp": {"yes_dollars": []}},
        {**snapshot(), "orderbook": {"yes": []}},
        snapshot(no_dollars=None),
        snapshot(no_dollars="0.30"),
        snapshot(yes_dollars=[["0.38", "1"], ["0.37", "1"]]),
        snapshot(yes_dollars=[["0.30", "1"], ["0.300", "2"]]),
        snapshot(yes_dollars=[["0.4015", "1"]]),
        snapshot(no_dollars=[["0.65", "1"]]),
        snapshot(yes_dollars=[["0.40", "2", "1"]]),
        snapshot(yes_dollars=[["0.40"]]),
        snapshot(yes_dollars=["01"]),
    ],
)
def test_incomplete_ambiguous_or_crossed_books_never_supply_a_quote(bad):
    with pytest.raises(ValueError):
        best_book(bad)


@pytest.mark.parametrize(
    "bad", ["0", "NaN", "Infinity", "1e-1", "-1", " 0.3", None, True, 1, 0.1, "0.22222"]
)
@pytest.mark.parametrize("column", [0, 1])
def test_malformed_level_including_an_off_top_level_is_rejected(bad, column):
    data = snapshot()
    data["orderbook_fp"]["yes_dollars"][0][column] = bad
    with pytest.raises(ValueError):
        best_book(data)


@pytest.mark.parametrize("path", ["outer", "inner"])
@pytest.mark.parametrize("alias", ["ticker", "market_ticker"])
def test_explicit_market_identity_must_agree(path, alias):
    data = snapshot()
    target = data if path == "outer" else data["orderbook_fp"]
    target[alias] = "OTHER"
    with pytest.raises(ValueError):
        best_book(data, ticker="FICTION")
    target[alias] = "FICTION"
    assert best_book(data, ticker="FICTION")["yes_bid"] == 0.39


def test_contradictory_aliases_do_not_need_a_reference_ticker_to_fail():
    data = snapshot()
    data.update(ticker="FICTION", market_ticker="OTHER")
    with pytest.raises(ValueError):
        best_book(data)


async def test_failed_refresh_cannot_leave_an_old_price_or_a_private_error(monkeypatch):
    client = AsyncMock()
    client.get_orderbook.side_effect = [
        snapshot(),
        ValueError("sensitive"),
        {**snapshot(), "ticker": "X"},
        snapshot(),
    ]
    monkeypatch.setattr(scan.asyncio, "sleep", AsyncMock())
    row = {"ticker": "FICTION"}
    for ok in (True, False, False, True):
        assert await scan.enrich(client, [row]) == [row]
        if ok:
            assert row["yes_ask"] == 0.4015 and "book_err" not in row
        else:
            assert set(row) == {"ticker", "book_err"} and "sensitive" not in str(row)


def test_scanner_distinguishes_half_empty_and_missing_book_from_snapshot(capsys):
    row = {
        "ticker": "FICTION",
        "vol24": 10,
        "cat": "demo",
        "q": "fiction",
        "dtc": 1,
        "snap_yes_ask": 0.52,
        "snap_no_ask": 0.49,
    }
    scan._print("demo", [{**row, "no_ask": 0.4815, "yes_ask": None}, row], True)
    printed = capsys.readouterr().out
    assert "0.4815" in printed and "unavailable" in printed and "0.52" not in printed
    scan._print("demo", [row], False)
    assert "snap" in capsys.readouterr().out
